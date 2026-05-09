import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from model_level_pipeline.analyzers.bottleneck_classifier import analyze_model, attribute_hotspots, classify_analysis
from model_level_pipeline.analyzers.op_grouping_trace_analyzer import group_trace_ops
from model_level_pipeline.analyzers.trace_analyzer import TraceAnalyzer, canonicalize_op_name
from model_level_pipeline.analyzers.hotspot_analyzer import build_analysis_report
from model_level_pipeline.core.automation import build_operator_optimization_flow
from model_level_pipeline.strategies.operator.drilldown import operator_drilldown_commands, operator_drilldown_targets
from model_level_pipeline.core.decision import DecisionConfig, DecisionEngine
from model_level_pipeline.core.optimization_point import OptimizationPoint, optimization_point_from_dict
from model_level_pipeline.core.path_planner import PathPlannerConfig, plan_paths, plan_paths_from_report
from model_level_pipeline.core.pipeline import OptimizationPipeline, build_model_workflow, build_plan_from_analysis, build_plan_from_artifacts
from model_level_pipeline.core.schema import AnalysisReport, AnalysisSource, BeamState, Bottleneck, Candidate, CombinationPlan, Direction, Experiment, Hotspot, Metric, Objective, OpGroupStat, Phase, Plan, ProfileReport, Result, Scenario, Variant, Verdict
from model_level_pipeline.core.state import OptimizationState
from model_level_pipeline.executors.patch_executor import (
    ActionHandle,
    ActionContext,
    ActionDispatcher,
    ActionNotImplementedError,
    ActionNotRegisteredError,
    PlanHandle,
    build_dispatch_apply_fn,
    build_dispatch_revert_fn,
)
from model_level_pipeline.executors.path_runner import PathRunnerConfig, run_path_candidates
from model_level_pipeline.executors.experiment_runner import (
    build_tool_command_plan,
    build_optimization_pipeline,
    make_analysis_fn,
    run_experiment,
)
from model_level_pipeline.executors.real_session_runner import (
    DEFAULT_MODELSCOPE_MODEL_ID,
    DEFAULT_YI_MODEL_DIR,
    ModelDownloadResult,
    RealSessionConfig,
    _parse_real_session_args,
    build_real_session_config_from_args,
    ensure_modelscope_model,
    inspect_transformers_model_dir,
    looks_like_hf_model_dir,
    looks_like_transformers_model_dir,
    real_session_candidates,
    run_real_session,
    write_run_artifacts_from_profile,
)
from model_level_pipeline.executors.vertical_smoke_runner import run_vertical_slice
from model_level_pipeline.infrastructure.artifacts import summarize_existing_tool_artifacts
from model_level_pipeline.infrastructure.workspace import ExperimentPaths, SessionPaths
from model_level_pipeline.reports.optimization_points import load_optimization_points_report
from model_level_pipeline.reports.recorder import JsonExperimentRecorder
from model_level_pipeline.strategies import all_actions, all_candidates, get_action, get_candidate, validate_registry
from model_level_pipeline.strategies.memory import CopyCastCleanupPatchActor, CopyCastCleanupPatchActorError
from model_level_pipeline.strategies.operator.drilldown_tools import build_bench_command, build_extract_command, load_bench_log, load_optimization_plan, parse_bench_output
from model_level_pipeline.tools.profile import (
    DeviceSpec,
    KernelRecord,
    ProfileConfig,
    _ensure_stdlib_profile_module,
    _records_from_npu_kernel_details,
    _build_npu_profile_kwargs,
    apply_analysis_preset,
    build_profile_command,
    build_profile_artifact_manifest,
    build_profile_report,
    classify_kernel,
    config_from_args,
    generate_profile_report,
    load_profile_report,
)
from model_level_pipeline.tools.dataset import load_prompt_dataset
from model_level_pipeline.tools import dataset as dataset_tools
from model_level_pipeline.tools.run_artifacts import (
    ModelRunArtifacts,
    ModelRunMetrics,
    TraceOpSummary,
    read_model_run_artifacts,
    trace_ops_from_summary,
    trace_ops_from_trace_file,
)
from model_level_pipeline.tools.source_patch_verify import build_source_patch_verify_command
from model_level_pipeline.tools.verify import build_verify_command, load_verification_json


class ArtifactAdapterTests(unittest.TestCase):
    def test_public_imports_are_stable(self):
        from model_level_pipeline.core.pipeline import build_plan
        from model_level_pipeline.core.schema import Objective, Scenario
        from model_level_pipeline.executors.experiment_runner import build_optimization_pipeline
        from model_level_pipeline.executors.patch_executor import ActionContext, ActionDispatcher
        from model_level_pipeline.strategies import all_candidates, get_candidate, validate_registry

        self.assertIsNotNone(build_plan)
        self.assertIsNotNone(build_optimization_pipeline)
        self.assertIsNotNone(Scenario)
        self.assertIsNotNone(Objective)
        self.assertIsNotNone(ActionContext)
        self.assertIsNotNone(ActionDispatcher)
        self.assertTrue(all_candidates())
        self.assertIsNotNone(get_candidate("memory.copy_cast_cleanup"))
        self.assertEqual(validate_registry(), [])

    def test_prompt_dataset_reads_jsonl_and_limits_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.jsonl"
            path.write_text(
                '{"prompt": "one"}\n{"prompt": "two"}\n{"prompt": "three"}\n',
                encoding="utf-8",
            )
            dataset = load_prompt_dataset(path, max_samples=2)

        self.assertEqual(dataset.prompts, ("one", "two"))
        self.assertEqual(dataset.manifest()["num_prompts"], 2)

    def test_source_patch_verify_command_compares_disabled_and_enabled_patch(self):
        cmd = build_source_patch_verify_command(
            repo_dir=Path("/tmp/repo"),
            module="transformers",
            class_name="AutoModelForCausalLM",
            pretrained="/tmp/model",
            input_shape="1,128",
            dtype="float16",
            workspace="/tmp/workspace/verify",
            dataset_path="/tmp/prompts.jsonl",
            max_samples=4,
            max_input_tokens=128,
            runner=["python"],
        )

        self.assertEqual(cmd.cwd, Path("/tmp/repo"))
        self.assertEqual(cmd.argv[:3], ["python", "-m", "model_level_pipeline.tools.source_patch_verify"])
        self.assertIn("--disable-env", cmd.argv)
        self.assertIn("AUTOKERNEL_DISABLE_NPU_RMSNORM_PATCH=1", cmd.argv)
        self.assertIn("/tmp/workspace/verify/verification_result.json", [str(path) for path in cmd.writes])

    def test_load_tokenizer_uses_local_files_only_for_local_transformers_dir(self):
        calls = []

        class FakeTokenizer:
            @classmethod
            def from_pretrained(cls, pretrained, **kwargs):
                calls.append((pretrained, kwargs))
                return object()

        class FakeTransformers:
            AutoTokenizer = FakeTokenizer

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "model"
            model_dir.mkdir()
            original_import = getattr(dataset_tools, "__import__", None)
            try:
                dataset_tools.__import__ = lambda *args, **kwargs: FakeTransformers
                tokenizer = dataset_tools.load_tokenizer("transformers", str(model_dir), trust_remote_code=True)
            finally:
                if original_import is None:
                    delattr(dataset_tools, "__import__")
                else:
                    dataset_tools.__import__ = original_import

        self.assertIsNotNone(tokenizer)
        self.assertEqual(calls[0][0], str(model_dir))
        self.assertTrue(calls[0][1]["trust_remote_code"])
        self.assertTrue(calls[0][1]["local_files_only"])

    def test_session_paths_create_stable_workspace_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = SessionPaths(
                root=Path(tmp) / "model_level_runs",
                model_slug="demo_model",
                scenario_slug="bs1_in2048_out128_fp16_npu",
                session_id="session_20260505_120000",
            )
            paths.write_session_files(metadata={"model_source": Path("/models/demo"), "patch_repo": Path("/repo/demo")})

            self.assertEqual(
                paths.session_dir,
                Path(tmp) / "model_level_runs" / "demo_model" / "bs1_in2048_out128_fp16_npu" / "session_20260505_120000",
            )
            for directory in (
                paths.baseline_artifacts,
                paths.current_dir,
                paths.available_patches_dir,
                paths.applied_patches_dir,
                paths.experiments_dir,
                paths.reports_dir,
            ):
                self.assertTrue(directory.is_dir(), str(directory))

            session_json = json.loads(paths.session_json.read_text())
            paths_json = json.loads(paths.paths_json.read_text())
            self.assertEqual(session_json["schema_version"], 1)
            self.assertEqual(session_json["metadata"]["model_source"], "/models/demo")
            self.assertEqual(paths_json["schema_version"], 1)
            self.assertEqual(paths_json["baseline"]["run_artifacts"], str(paths.baseline_artifacts))
            self.assertEqual(paths_json["current"]["latest_experiment"], str(paths.latest_experiment_json))
            self.assertEqual(paths_json["reports"]["patch_points"], str(paths.patch_points_md))
            json.dumps(paths.to_dict())

    def test_experiment_paths_separate_before_after_and_write_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = SessionPaths(
                root=Path(tmp) / "model_level_runs",
                model_slug="demo_model",
                scenario_slug="bs1_in2048_out128_bf16_npu_tp4",
                session_id="session_001",
            )
            experiment = session.experiment(
                experiment_id="exp_0001_memory_copy_cast_cleanup",
                candidate_id="memory.copy_cast_cleanup",
            )
            self.assertIsInstance(experiment, ExperimentPaths)
            experiment.create()

            self.assertNotEqual(experiment.before_artifacts, experiment.after_artifacts)
            self.assertEqual(experiment.patch_file.name, "patch.patch")
            self.assertEqual(experiment.patch_manifest_json.name, "patch_manifest.json")
            for directory in (
                experiment.before_artifacts,
                experiment.apply_dir,
                experiment.backup_dir,
                experiment.verify_dir,
                experiment.measure_dir,
                experiment.after_artifacts,
            ):
                self.assertTrue(directory.is_dir(), str(directory))

            before_manifest = experiment.write_run_artifacts_manifest(
                experiment.before_artifacts,
                Path("/runs/demo/before"),
            )
            after_manifest = experiment.write_run_artifacts_manifest(
                experiment.after_artifacts,
                Path("/runs/demo/after"),
            )
            before_data = json.loads(before_manifest.read_text())
            after_data = json.loads(after_manifest.read_text())
            self.assertEqual(before_data["mode"], "reference")
            self.assertEqual(before_data["source_run_dir"], "/runs/demo/before")
            self.assertEqual(after_data["source_run_dir"], "/runs/demo/after")
            self.assertEqual(experiment.to_dict()["before"]["run_artifacts"], str(experiment.before_artifacts))
            self.assertEqual(experiment.to_dict()["after"]["run_artifacts"], str(experiment.after_artifacts))
            json.dumps(experiment.to_dict())

    def test_trace_summary_merges_top_and_selected_ops(self):
        summary = {
            "top_ops_ms": [
                {"name": "aten::to", "duration_ms": 10.0},
                {"name": "aten::matmul", "duration_ms": 5.0},
            ],
            "selected_ops_ms": {"aten::to": 12.5, "npu::npu_rms_norm": 3.0},
        }
        by_name = {h.name: h.duration_ms for h in trace_ops_from_summary(summary, source="unit")}
        self.assertEqual(by_name["aten::to"], 12.5)
        self.assertEqual(by_name["aten::matmul"], 5.0)
        self.assertEqual(by_name["npu::npu_rms_norm"], 3.0)

    def test_trace_file_aggregates_complete_events_in_milliseconds(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "trace.json"
            trace_path.write_text(json.dumps({"traceEvents": [
                {"ph": "X", "name": "aten::to", "dur": 1000},
                {"ph": "X", "name": "aten::to", "dur": 2500},
                {"ph": "i", "name": "ignored", "dur": 999999},
            ]}))
            hotspots = trace_ops_from_trace_file(trace_path)
        self.assertEqual(hotspots[0].name, "aten::to")
        self.assertEqual(hotspots[0].duration_ms, 3.5)

    def test_read_model_run_artifacts_uses_best_experiment_trace_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "experiments").mkdir()
            (root / "optimization_result.json").write_text(json.dumps({
                "model_id": "unit-model",
                "status": "completed",
                "before": {"latency_s": 4.0},
                "after": {"latency_s": 2.0},
                "optimization": {"best_experiment": "experiment_001"},
            }))
            (root / "optimization_experiments_summary.json").write_text(json.dumps({
                "best_experiment": "experiment_001",
                "experiments": [{"name": "experiment_001", "latency_s": 2.0}],
            }))
            (root / ".status.json").write_text(json.dumps({"autokernel": {"status": "completed"}}))
            (root / "experiments" / "experiment_001.json").write_text(json.dumps({
                "experiment": "experiment_001",
                "trace_summary": {"top_ops_ms": [{"name": "aten::to", "duration_ms": 9.0}]},
            }))

            artifacts = read_model_run_artifacts(root)

        self.assertEqual(artifacts.model_id, "unit-model")
        self.assertEqual(artifacts.metrics.speedup, 2.0)
        self.assertEqual(artifacts.trace_ops[0].name, "aten::to")


class PipelineTests(unittest.TestCase):
    def test_trace_analyzer_normalizes_and_groups_ops(self):
        self.assertEqual(canonicalize_op_name("aten::_to_copy"), "copy_cast")
        self.assertEqual(canonicalize_op_name("decode_scaled_dot_product_attention"), "attention")
        summary = TraceAnalyzer().analyze([
            TraceOpSummary("decode_scaled_dot_product_attention", 60.0, "decode"),
            TraceOpSummary("aten::_to_copy", 20.0, "unit"),
            TraceOpSummary("aten::copy_", 10.0, "unit"),
            TraceOpSummary("hccl_allreduce", 10.0, "unit"),
        ])
        by_group = {(group.group, group.phase): group for group in summary.hot_groups}
        self.assertAlmostEqual(by_group[("attention", Phase.DECODE)].ratio, 0.6)
        self.assertAlmostEqual(by_group[("copy_cast", Phase.E2E)].ratio, 0.3)
        self.assertIn("parallel:communication_seen", summary.facts)

    def test_analysis_report_classifies_bottlenecks_with_candidate_tags(self):
        artifacts = ModelRunArtifacts(
            run_dir=Path("/tmp/run"),
            model_id="unit-model",
            status="completed",
            current_best_experiment="experiment_001",
            metrics=ModelRunMetrics(tpot_ms=11.0),
            trace_ops=[
                TraceOpSummary("decode_scaled_dot_product_attention", 55.0, "decode"),
                TraceOpSummary("aten::_to_copy", 12.0, "unit"),
                TraceOpSummary("aten::copy_", 8.0, "unit"),
                TraceOpSummary("npu::npu_rms_norm", 5.0, "unit"),
            ],
        )
        analysis = classify_analysis(build_analysis_report(artifacts, scenario=Scenario(model_name="unit-model", output_len=32)))
        by_type = {b.type: b for b in analysis.bottlenecks}
        self.assertIn("attention_decode", by_type)
        self.assertIn("copy_cast", by_type)
        self.assertIn("fused_attention", by_type["attention_decode"].candidate_tags)
        self.assertIn("copy_cast_cleanup", by_type["copy_cast"].candidate_tags)
        self.assertIn("candidate_tag:fused_attention", analysis.facts)

        plan = build_plan_from_analysis(analysis)
        self.assertEqual(plan.model_id, "unit-model")
        self.assertTrue(any(candidate.target == "attention_layout" for candidate in plan.candidates))
        self.assertTrue(any("Bottlenecks:" in note for note in plan.notes))

    def test_analyze_model_reads_run_artifacts_into_analysis_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "experiments").mkdir()
            (root / "optimization_result.json").write_text(json.dumps({
                "model_id": "unit-model",
                "status": "completed",
                "optimization": {"best_experiment": "experiment_001"},
            }))
            (root / "optimization_experiments_summary.json").write_text(json.dumps({
                "best_experiment": "experiment_001",
                "experiments": [{"name": "experiment_001"}],
            }))
            (root / ".status.json").write_text(json.dumps({"autokernel": {"status": "completed"}}))
            (root / "experiments" / "experiment_001.json").write_text(json.dumps({
                "experiment": "experiment_001",
                "trace_summary": {
                    "top_ops_ms": [
                        {"name": "decode_scaled_dot_product_attention", "duration_ms": 70.0},
                        {"name": "aten::_to_copy", "duration_ms": 20.0},
                        {"name": "aten::copy_", "duration_ms": 10.0},
                    ]
                },
            }))
            analysis = analyze_model(root, scenario=Scenario(model_name="unit-model", output_len=16))
        self.assertEqual(analysis.scenario.model_name, "unit-model")
        self.assertEqual(analysis.hotspots[0].target, "attention")
        self.assertEqual(analysis.bottlenecks[0].type, "attention_decode")

    def test_group_trace_ops_aggregates_duplicate_profile_and_trace_names(self):
        grouped = group_trace_ops([
            TraceOpSummary("aten::to", 10.0, "trace_summary"),
            TraceOpSummary("aten::to", 2.5, "profile_report"),
            TraceOpSummary("aclnnMatmul", 7.0, "profile_report"),
        ])
        by_name = {op.name: op for op in grouped}
        self.assertEqual(by_name["aten::to"].duration_ms, 12.5)
        self.assertEqual(by_name["aten::to"].count, 2)
        self.assertEqual(by_name["aten::to"].sources, ("profile_report", "trace_summary"))

    def test_profile_kernel_silu_classifies_as_fused_mlp(self):
        self.assertEqual(classify_kernel("aclnnSilu_SiluAiCore_Swish"), "fused_mlp")

    def test_attribute_hotspots_groups_low_level_ops_into_model_targets(self):
        candidates = attribute_hotspots([
            TraceOpSummary("aten::to", 100.0, "unit"),
            TraceOpSummary("aten::_to_copy", 90.0, "unit"),
            TraceOpSummary("aten::copy_", 80.0, "unit"),
            TraceOpSummary("aten::scaled_dot_product_attention", 70.0, "unit"),
            TraceOpSummary("aten::transpose", 50.0, "unit"),
            TraceOpSummary("aclnnMean", 20.0, "unit"),
            TraceOpSummary("aclnnRsqrt", 20.0, "unit"),
            TraceOpSummary("fused_mlp", 20.0, "profile_report"),
            TraceOpSummary("aclnnSilu_SiluAiCore_Swish", 15.0, "unit"),
            TraceOpSummary("aten::cat", 15.0, "unit"),
            TraceOpSummary("aten::matmul", 60.0, "unit"),
        ])
        by_target = {c.target: c for c in candidates}
        self.assertIn("copy_cast_cleanup", by_target)
        self.assertFalse(by_target["copy_cast_cleanup"].op_level_drilldown)
        self.assertIn("attention_layout", by_target)
        self.assertIn("rmsnorm_fusion", by_target)
        self.assertIn("swiglu_fusion", by_target)
        self.assertIn("op_level_kernel", by_target)
        self.assertEqual(by_target["attention_layout"].strategy_family, "attention")
        self.assertEqual(by_target["op_level_kernel"].phase, "operator_drilldown")

    def test_generic_copy_does_not_create_kv_cache_candidate(self):
        targets = {c.target for c in attribute_hotspots([TraceOpSummary("aten::copy_", 100.0, "unit")])}
        self.assertIn("copy_cast_cleanup", targets)
        self.assertNotIn("kv_cache_layout", targets)

    def test_build_plan_from_artifacts_keeps_artifact_boundary(self):
        artifacts = ModelRunArtifacts(
            run_dir=Path("/tmp/run"),
            model_id="unit-model",
            status="completed",
            current_best_experiment="experiment_001",
            metrics=ModelRunMetrics(baseline_latency_s=4.0, current_best_latency_s=2.0),
            trace_ops=[TraceOpSummary("aten::to", 10.0, "unit")],
        )
        plan = build_plan_from_artifacts(artifacts)
        self.assertEqual(plan.speedup, 2.0)
        self.assertEqual(plan.run_dir, "/tmp/run")
        self.assertEqual(plan.to_dict()["run_dir"], "/tmp/run")
        self.assertEqual(plan.candidates[0].target, "copy_cast_cleanup")

    def test_build_tool_command_plan_uses_direct_tool_helpers(self):
        command_plan = build_tool_command_plan(
            repo_dir=Path("/repo"),
            pretrained="/models/yi",
            input_shape="1,2048",
            dtype="bfloat16",
            runner=["./scripts/uv-run-ascend.sh"],
        )
        self.assertIn("model_level_pipeline.tools.profile", command_plan.profile.argv)
        self.assertIn("verify.py", command_plan.verify.argv)
        self.assertNotIn("extract", command_plan.to_dict())
        self.assertNotIn("bench", command_plan.to_dict())

    def test_model_workflow_drills_down_only_for_drilldown_candidates(self):
        artifacts = ModelRunArtifacts(
            run_dir=Path("/tmp/run"),
            model_id="unit-model",
            status="completed",
            current_best_experiment="experiment_001",
            metrics=ModelRunMetrics(baseline_latency_s=4.0, current_best_latency_s=2.0),
            trace_ops=[
                TraceOpSummary("aten::to", 10.0, "unit"),
                TraceOpSummary("aten::matmul", 8.0, "unit"),
            ],
        )
        plan = build_plan_from_artifacts(artifacts)
        commands = build_tool_command_plan(repo_dir=Path("/repo"))
        steps = build_model_workflow(plan, commands)
        copy_steps = [s for s in steps if s.target == "copy_cast_cleanup"]
        op_steps = [s for s in steps if s.target == "op_level_kernel"]
        self.assertFalse(any(s.name == "bench_single_kernel" for s in copy_steps))
        self.assertTrue(any(s.name == "bench_single_kernel" for s in op_steps))

    def test_operator_optimization_flow_lists_reusable_assets_and_drilldown_targets(self):
        artifacts = ModelRunArtifacts(
            run_dir=Path("/tmp/run"),
            model_id="unit-model",
            status="completed",
            current_best_experiment="experiment_001",
            metrics=ModelRunMetrics(baseline_latency_s=4.0, current_best_latency_s=2.0),
            trace_ops=[
                TraceOpSummary("aten::to", 10.0, "unit"),
                TraceOpSummary("aten::matmul", 8.0, "unit"),
            ],
        )
        plan = build_plan_from_artifacts(artifacts)
        commands = build_tool_command_plan(repo_dir=Path("/repo"))
        flow = build_operator_optimization_flow(plan, commands)
        assets = {asset.name for asset in flow.reusable_assets}
        self.assertIn("full_model_profiler", assets)
        self.assertIn("single_operator_bench", assets)
        drilldown_phase = [phase for phase in flow.phases if phase.name == "04_operator_drilldown_loop"][0]
        self.assertIn("op_level_kernel", drilldown_phase.candidate_targets)
        self.assertNotIn("copy_cast_cleanup", drilldown_phase.candidate_targets)
        self.assertEqual(operator_drilldown_targets(plan), drilldown_phase.candidate_targets)
        self.assertIn("model_level_pipeline.strategies.operator.extract", operator_drilldown_commands(commands)[0])

    def test_summarize_existing_tool_artifacts_reads_workspace_and_run_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "workspace").mkdir()
            (repo / "workspace" / "verification_result.json").write_text(json.dumps({
                "model": "unit-model",
                "verification": {"correctness": "PASS"},
                "summary": {"end_to_end_speedup": 1.2, "optimized_latency_ms": 8.0},
            }))
            (repo / "workspace" / "operator_drilldown_plan.json").write_text(json.dumps({
                "covered_device_time_pct": 70.0,
                "kernels_to_optimize": [{"rank": 1, "file": "workspace/kernel_matmul_1.py", "op_type": "matmul"}],
            }))
            (repo / "run.log").write_text("kernel_type: matmul\ncorrectness: PASS\nspeedup_vs_pytorch: 1.100x\n")
            summary = summarize_existing_tool_artifacts(repo)
        self.assertEqual(summary["verification"]["correctness"], "PASS")
        self.assertEqual(summary["extract"]["targets"], 1)
        self.assertEqual(summary["bench"]["speedup_vs_pytorch"], 1.1)


class ProfileToolTests(unittest.TestCase):
    def test_read_profile_report_maps_top_kernels_to_trace_ops(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile_report.json"
            path.write_text(json.dumps({
                "model": "unit-model",
                "device_name": "NPU",
                "total_device_time_ms": 12.0,
                "top_kernels": [
                    {
                        "rank": 1,
                        "name": "aclnnMatmul",
                        "op_type": "matmul",
                        "shape_info": "M=2,N=3,K=4",
                        "device_time_ms": 7.5,
                        "call_count": 3,
                        "avg_time_us": 2500.0,
                        "pct_total": 62.5,
                        "cumulative_pct": 62.5,
                        "roofline": "compute-bound",
                        "autokernel_supported": True,
                        "optimization_priority": "HIGH",
                    },
                    {"rank": 2, "name": "aclnnCast", "op_type": "other", "device_time_ms": 2.0, "pct_total": 16.7},
                ],
                "optimization_summary": {
                    "supported_kernels_pct": 62.5,
                    "top5_pct": 79.2,
                    "estimated_max_speedup": "1.7x (Amdahl)",
                },
            }))
            report = load_profile_report(path)

        self.assertEqual(report.model, "unit-model")
        self.assertEqual(report.ops[0].name, "aclnnMatmul")
        self.assertEqual(report.ops[0].shape_info, "M=2,N=3,K=4")
        self.assertEqual(report.ops[0].cumulative_pct, 62.5)
        self.assertEqual(report.ops[0].optimization_priority, "HIGH")
        self.assertTrue(report.ops[0].autokernel_supported)
        self.assertEqual(report.optimization_summary.supported_kernels_pct, 62.5)
        self.assertEqual(report.optimization_summary.top5_pct, 79.2)
        self.assertEqual(report.optimization_summary.estimated_max_speedup, "1.7x (Amdahl)")
        self.assertEqual(report.trace_ops()[1]["name"], "aclnnCast")

    def test_build_profile_command_is_non_executing_command_plan(self):
        cmd = build_profile_command(
            repo_dir=Path("/repo"),
            pretrained="/models/yi",
            input_shape="1,2048",
            dtype="bfloat16",
            runner=["./scripts/uv-run-ascend.sh"],
            dataset_path="data/prompts.jsonl",
            max_samples=8,
            max_input_tokens=256,
        )
        self.assertEqual(cmd.cwd, Path("/repo"))
        self.assertIn("-m", cmd.argv)
        self.assertIn("model_level_pipeline.tools.profile", cmd.argv)
        self.assertIn("--pretrained", cmd.argv)
        self.assertIn("/models/yi", cmd.argv)
        self.assertIn("--profiler-level", cmd.argv)
        self.assertIn("L0", cmd.argv)
        self.assertIn("--dataset-path", cmd.argv)
        self.assertIn("--max-samples", cmd.argv)
        self.assertIn("--max-input-tokens", cmd.argv)
        self.assertEqual(cmd.writes, [Path("/repo/workspace/profile_report.json")])

    def test_profile_config_from_args_uses_l0_by_default(self):
        args = config_from_args(type("Args", (), {
            "model": "demo.py",
            "module": None,
            "class_name": "Demo",
            "pretrained": None,
            "input_shape": "2,16",
            "dtype": "float16",
            "device": "auto",
            "profiler_level": "L0",
            "analysis_preset": "standard",
            "warmup_iters": 1,
            "profile_iters": 2,
            "output": Path("workspace/profile_report.json"),
            "profiler_output_dir": Path("workspace/npu_profiler"),
            "dataset_path": None,
            "prompt_field": "prompt",
            "max_samples": None,
            "max_input_tokens": None,
            "export_trace": False,
            "record_shapes": False,
            "skip_first": 0,
            "allow_cpu": False,
        })())
        self.assertEqual(args.input_shape, (2, 16))
        self.assertEqual(args.profiler_level, "L0")
        self.assertEqual(args.analysis_preset, "standard")
        self.assertIsNone(args.record_shapes)
        self.assertIsNone(args.dataset_path)

    def test_analysis_presets_upgrade_capture_for_external_skills(self):
        standard = ProfileConfig(model="demo.py", class_name="Demo", analysis_preset="standard")
        self.assertEqual(apply_analysis_preset(standard), standard)

        anomaly = apply_analysis_preset(ProfileConfig(model="demo.py", class_name="Demo", analysis_preset="anomaly"))
        self.assertEqual(anomaly.profiler_level, "L1")
        self.assertTrue(anomaly.record_shapes)
        self.assertTrue(anomaly.export_trace)

        deep = apply_analysis_preset(ProfileConfig(model="demo.py", class_name="Demo", analysis_preset="deep"))
        self.assertEqual(deep.profiler_level, "L2")
        self.assertTrue(deep.record_shapes)
        self.assertTrue(deep.export_trace)

    def test_classify_kernel_includes_ascend_ops(self):
        self.assertEqual(classify_kernel("aclnnMatmul"), "matmul")
        self.assertEqual(classify_kernel("aclnnFlashAttentionScore"), "flash_attention")
        self.assertEqual(classify_kernel("aclnnPowTensorScalar"), "rmsnorm")
        self.assertEqual(classify_kernel("aclnnRepeatInterleaveIntWithDim"), "rotary_embedding")
        self.assertEqual(classify_kernel("aclnnCast"), "copy_cast")

    def test_build_profile_report_keeps_profile_report_schema(self):
        config = ProfileConfig(
            model="demo.py",
            class_name="Demo",
            input_shape=(1, 8),
            dtype="float16",
            profiler_level="L1",
            profile_iters=2,
            output=Path("workspace/profile_report.json"),
            profiler_output_dir=Path("workspace/npu_profiler"),
        )
        report = build_profile_report(
            [
                KernelRecord("aclnnMatmul", "matmul", 2000.0, 2, "[[1, 8], [8, 8]]"),
                KernelRecord("aclnnCast", "copy_cast", 500.0, 1, ""),
            ],
            DeviceSpec(kind="npu", device="npu:0", name="Ascend910B"),
            config,
            "Demo from demo.py",
            artifacts={"profiler_output_dir": "workspace/npu_profiler"},
        )
        self.assertEqual(report["producer"], "model_level_pipeline.tools.profile")
        self.assertEqual(report["schema_version"], 3)
        self.assertEqual(report["profiler_level"], "L1")
        self.assertEqual(report["analysis_preset"], "standard")
        self.assertEqual(report["total_device_time_ms"], 2.5)
        self.assertEqual(report["top_kernels"][0]["device_time_ms"], 2.0)
        self.assertEqual(report["top_kernels"][0]["op_type"], "matmul")
        self.assertEqual(report["top_kernels"][1]["op_type"], "copy_cast")
        self.assertIn("optimization_summary", report)

    def test_profile_tool_preloads_stdlib_profile_before_torch_import(self):
        previous = sys.modules.pop("profile", None)
        try:
            _ensure_stdlib_profile_module()
            loaded = sys.modules.get("profile")
            self.assertIsNotNone(loaded)
            self.assertTrue(str(getattr(loaded, "__file__", "")).endswith("/profile.py"))
            self.assertTrue(hasattr(loaded, "run"))
        finally:
            if previous is not None:
                sys.modules["profile"] = previous

    def test_profile_tool_reads_npu_kernel_details_csv_when_key_averages_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "npu_profiler" / "node" / "ASCEND_PROFILER_OUTPUT"
            output.mkdir(parents=True)
            (output / "kernel_details.csv").write_text(
                "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us),Wait Time(us),Block Dim\n"
                "0,aclnnCast_CastAiCore_Cast,N/A,N/A,1,0.5,0,0\n"
                "0,aclnnCast_CastAiCore_Cast,N/A,N/A,2,0.7,0,0\n"
                "0,aclnnMatmul_MatMulCommon_MatMulV2,N/A,N/A,3,5.0,0,0\n",
                encoding="utf-8",
            )
            records = _records_from_npu_kernel_details(Path(tmp) / "npu_profiler")

        by_name = {record.name: record for record in records}
        self.assertEqual(by_name["aclnnCast_CastAiCore_Cast"].device_time_us, 1.2)
        self.assertEqual(by_name["aclnnCast_CastAiCore_Cast"].call_count, 2)
        self.assertEqual(by_name["aclnnCast_CastAiCore_Cast"].op_type, "copy_cast")
        self.assertEqual(records[0].name, "aclnnMatmul_MatMulCommon_MatMulV2")

    def test_npu_profile_kwargs_default_to_trace_handler_and_l0(self):
        class FakeSchedule:
            def __call__(self, **kwargs):
                self.kwargs = kwargs
                return ("schedule", kwargs)

        class FakeProfiler:
            class ProfilerActivity:
                CPU = "CPU"
                NPU = "NPU"

            schedule = FakeSchedule()

            @staticmethod
            def tensorboard_trace_handler(path):
                return ("handler", path)

        class FakeTorchNpu:
            profiler = FakeProfiler

        config = ProfileConfig(
            model="demo.py",
            class_name="Demo",
            input_shape=(1, 8),
            profiler_level="L0",
            profile_iters=3,
            profiler_output_dir=Path("workspace/npu_profiler"),
        )
        kwargs = _build_npu_profile_kwargs(FakeTorchNpu, config)
        self.assertEqual(kwargs["activities"], ["NPU"])
        self.assertEqual(kwargs["on_trace_ready"], ("handler", "workspace/npu_profiler"))
        self.assertNotIn("record_shapes", kwargs)

    def test_profile_manifest_detects_anomaly_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kernel_details.csv").write_text("Name,Task Type,Start Time(us),Duration(us)\nMatMul,AI_CORE,0,10\n")
            (root / "op_summary_0.csv").write_text("Op Name,Total Duration(us)\nMatMul,10\n")
            (root / "trace_view.json").write_text("{}")

            manifest = build_profile_artifact_manifest(
                root,
                report_path=Path("workspace/profile_report.json"),
                config=ProfileConfig(model="demo.py", class_name="Demo", analysis_preset="anomaly", profiler_level="L1"),
            )

        self.assertTrue(manifest["readiness"]["anomaly_ready"])
        self.assertEqual(manifest["readiness"]["anomaly_missing"], [])
        self.assertIn("kernel_details.csv", manifest["anomaly_analysis"]["artifacts"]["kernel_details"])
        self.assertEqual(sorted(manifest["readiness"]), ["anomaly_missing", "anomaly_ready"])
        self.assertEqual(sorted(manifest["anomaly_analysis"]), ["artifacts", "required_by_skill"])

    def test_profile_manifest_reports_missing_anomaly_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kernel_details.csv").write_text("")

            manifest = build_profile_artifact_manifest(root)

        self.assertFalse(manifest["readiness"]["anomaly_ready"])
        self.assertIn("op_summary", manifest["readiness"]["anomaly_missing"])
        self.assertIn("trace_view", manifest["readiness"]["anomaly_missing"])
        self.assertTrue(any("ascend-profiling-anomaly" in item for item in manifest["recommendations"]))


class VerifyToolTests(unittest.TestCase):
    def test_load_verification_json_extracts_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "verification_result.json"
            path.write_text(json.dumps({
                "model": "GPT2",
                "input_shape": "1,1024",
                "dtype": "float16",
                "device_name": "Ascend910B",
                "reference": {"latency_ms": 10.0},
                "optimized": {"latency_ms": 8.0, "kernels_replaced": [{"type": "matmul"}]},
                "verification": {"correctness": "PASS", "max_abs_error": 0.001, "mean_abs_error": 0.0001},
                "summary": {"end_to_end_speedup": 1.25},
            }))
            report = load_verification_json(path)
        self.assertEqual(report.correctness, "PASS")
        self.assertEqual(report.kernels_replaced, 1)
        self.assertEqual(report.original_latency_ms, 10.0)
        self.assertEqual(report.optimized_latency_ms, 8.0)
        self.assertEqual(report.end_to_end_speedup, 1.25)

    def test_build_verify_command_is_non_executing_command_plan(self):
        cmd = build_verify_command(
            repo_dir=Path("/repo"),
            model="models/gpt2.py",
            class_name="GPT2",
            input_shape="1,1024",
            workspace="/tmp/workspace",
            output_json="workspace/custom_verify.json",
            warmup=1,
            timed=2,
            dataset_path="data/prompts.jsonl",
            max_samples=4,
            max_input_tokens=128,
        )
        self.assertIn("verify.py", cmd.argv)
        self.assertIn("--workspace", cmd.argv)
        self.assertIn("--json", cmd.argv)
        self.assertIn("--dataset-path", cmd.argv)
        self.assertIn("--max-samples", cmd.argv)
        self.assertIn("--max-input-tokens", cmd.argv)
        self.assertIn(Path("/tmp/workspace"), cmd.reads)
        self.assertIn(Path("/repo/data/prompts.jsonl"), cmd.reads)
        self.assertIn(Path("/tmp/workspace/verification_result.json"), cmd.writes)
        self.assertIn(Path("/repo/workspace/custom_verify.json"), cmd.writes)


class ExtractToolTests(unittest.TestCase):
    def test_load_optimization_plan_extracts_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "optimization_plan.json"
            path.write_text(json.dumps({
                "covered_device_time_pct": 55.5,
                "kernels_to_optimize": [{
                    "rank": 1,
                    "file": "workspace/kernel_matmul_1.py",
                    "op_type": "matmul",
                    "model_shape": {"M": 2, "N": 3, "K": 4},
                    "device_time_ms": 7.0,
                    "pct_total": 55.5,
                    "estimated_speedup_potential": "2-3x",
                }],
            }))
            plan = load_optimization_plan(path)
        self.assertEqual(plan.covered_device_time_pct, 55.5)
        self.assertEqual(plan.kernels_to_optimize[0].device_time_ms, 7.0)
        self.assertEqual(plan.kernels_to_optimize[0].op_type, "matmul")
        self.assertEqual(plan.kernels_to_optimize[0].model_shape["K"], 4)

    def test_build_extract_command_is_non_executing_command_plan(self):
        cmd = build_extract_command(repo_dir=Path("/repo"), report="workspace/profile_report.json", top=3, kernel_type="matmul", backend="npu")
        self.assertIn("model_level_pipeline.strategies.operator.extract", cmd.argv)
        self.assertIn("--top", cmd.argv)
        self.assertIn("3", cmd.argv)
        self.assertIn("--kernel-type", cmd.argv)
        self.assertEqual(cmd.writes, [Path("/repo/workspace/operator_drilldown_plan.json")])


class BenchToolTests(unittest.TestCase):
    def test_parse_bench_output_reads_greppable_metrics(self):
        result = parse_bench_output("""
=== FINAL ===
kernel_type: matmul
correctness: PASS
throughput_tflops: 12.300
speedup_vs_pytorch: 1.234x
pct_peak_compute: 4.5%
pct_peak_bandwidth: 33.0%
bench_time_seconds: 9.8
latency_us: 10.20
latency_ms: 0.0102
bandwidth_gb_s: 456.7
peak_vram_mb: 128.0
pytorch_latency_us: 12.34
kernel_latency_us: 10.20
kernel_tflops: 12.300
bottleneck: memory_bound
""")
        self.assertEqual(result.kernel_type, "matmul")
        self.assertEqual(result.correctness, "PASS")
        self.assertEqual(result.speedup_vs_pytorch, 1.234)
        self.assertEqual(result.pct_peak_compute, 4.5)
        self.assertEqual(result.bottleneck, "memory_bound")

    def test_load_bench_log_and_build_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.log"
            path.write_text("kernel_type: rmsnorm\ncorrectness: FAIL\nthroughput_tflops: 0.000\n")
            result = load_bench_log(path)
        self.assertEqual(result.kernel_type, "rmsnorm")
        self.assertEqual(result.correctness, "FAIL")

        cmd = build_bench_command(repo_dir=Path("/repo"), kernel="rmsnorm", sizes="large", quick=True, profile=True, log_path="run.log")
        self.assertIn("model_level_pipeline.strategies.operator.bench", cmd.argv)
        self.assertIn("--quick", cmd.argv)
        self.assertIn(Path("/repo/run.log"), cmd.writes)
        self.assertIn(Path("/repo/traces/operator_kernel_trace.json"), cmd.writes)


class CoreClosedLoopTests(unittest.TestCase):
    def test_decision_engine_proposes_highest_value_applicable_candidate(self):
        scenario = Scenario(model_name="unit")
        profile = ProfileReport(
            scenario=scenario,
            metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            hotspots=[Hotspot("attention", 0.5), Hotspot("rmsnorm", 0.1)],
        )
        registry = [
            Candidate("operator.rmsnorm", "RMSNorm", "operator", "rmsnorm", Phase.E2E, "operator:rmsnorm", expected_local_speedup=3.0, risk=0.1, cost=0.1),
            Candidate("attention.fused", "Fused Attention", "attention", "attention", Phase.E2E, "attention:fused", expected_local_speedup=2.0, risk=0.1, cost=0.1),
        ]
        state = OptimizationState(state_id="state", model_id="unit")
        decision = DecisionEngine(Objective(primary_metric="tpot_ms"))
        plan = decision.propose_next(state, profile, registry)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.candidates[0].id, "attention.fused")

    def test_decision_engine_consumes_analysis_bottlenecks_and_candidate_tags(self):
        scenario = Scenario(model_name="unit", output_len=32)
        analysis = AnalysisReport(
            profile_id="unit",
            scenario=scenario,
            metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER, phase=Phase.DECODE)},
            hotspots=(Hotspot("attention", 0.45, Phase.DECODE),),
            bottlenecks=(
                Bottleneck(
                    type="attention_decode",
                    phase=Phase.DECODE,
                    severity=0.45,
                    confidence=0.9,
                    evidence=("attention ratio=45%",),
                    candidate_tags=("fused_attention", "decode_path"),
                ),
            ),
            facts=frozenset({"phase:decode_seen"}),
        )
        registry = [
            Candidate("memory.copy", "Copy cleanup", "memory", "copy_cast", Phase.E2E, "memory:copy", expected_local_speedup=2.0, risk=0.1, cost=0.1),
            Candidate("attention.fused", "Fused Attention", "attention", "attention", Phase.DECODE, "attention:fused", expected_local_speedup=2.0, risk=0.1, cost=0.1, tags=("fused_attention",)),
        ]
        decision = DecisionEngine(Objective(primary_metric="tpot_ms"))
        plan = decision.propose_next_from_analysis(OptimizationState(state_id="state", model_id="unit"), analysis, registry)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.candidates[0].id, "attention.fused")
        self.assertIn("bottleneck=attention_decode", plan.reason)
        self.assertIn("candidate_tags=fused_attention,decode_path", plan.reason)

    def test_decision_engine_analysis_facts_help_kv_cache_candidate(self):
        scenario = Scenario(model_name="unit", output_len=128)
        analysis = AnalysisReport(
            profile_id="unit",
            scenario=scenario,
            metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER, phase=Phase.DECODE)},
            hotspots=(Hotspot("kv_cache", 0.18, Phase.DECODE),),
            bottlenecks=(
                Bottleneck(
                    type="kv_cache_memory",
                    phase=Phase.DECODE,
                    severity=0.18,
                    confidence=0.8,
                    evidence=("kv ratio=18%",),
                    candidate_tags=("paged_cache", "cache_layout"),
                ),
            ),
            facts=frozenset({"decode:kv_cache_seen"}),
        )
        registry = [
            Candidate("kv.paged", "Paged Cache", "kv_cache", "kv_cache", Phase.DECODE, "kv:paged", expected_local_speedup=1.8, risk=0.2, cost=0.2, tags=("paged_cache",)),
            Candidate("operator.matmul", "Matmul Kernel", "operator", "matmul", Phase.E2E, "operator:matmul", expected_local_speedup=3.0, risk=0.1, cost=0.1),
        ]
        plan = DecisionEngine(Objective(primary_metric="tpot_ms")).propose_next_from_analysis(
            OptimizationState(state_id="state", model_id="unit"),
            analysis,
            registry,
        )
        self.assertIsNotNone(plan)
        self.assertEqual(plan.candidates[0].id, "kv.paged")

    def test_candidate_dependencies_require_real_applied_candidate_not_facts(self):
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("layout.ready")
        candidate = Candidate(
            "attention.fused",
            "Fused Attention",
            "attention",
            "attention",
            Phase.DECODE,
            "attention:fused",
            dependencies=("layout.ready",),
        )

        self.assertFalse(state.can_apply(candidate))

        state.applied_candidates.append("layout.ready")
        self.assertTrue(state.can_apply(candidate))

    def test_decision_engine_ranks_top_k_variants_per_family(self):
        scenario = Scenario(model_name="unit")
        profile = ProfileReport(
            scenario=scenario,
            metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            hotspots=[Hotspot("copy_cast", 0.6), Hotspot("attention", 0.5)],
        )
        registry = [
            Candidate("memory.fast", "Fast Memory", "memory", "copy_cast", Phase.E2E, "memory.fast", expected_local_speedup=2.0, risk=0.1, cost=0.1),
            Candidate("memory.medium", "Medium Memory", "memory", "copy_cast", Phase.E2E, "memory.medium", expected_local_speedup=1.8, risk=0.1, cost=0.1),
            Candidate("memory.slow", "Slow Memory", "memory", "copy_cast", Phase.E2E, "memory.slow", expected_local_speedup=1.2, risk=0.1, cost=0.1),
            Candidate("attention.fast", "Fast Attention", "attention", "attention", Phase.E2E, "attention.fast", expected_local_speedup=1.7, risk=0.1, cost=0.1),
        ]
        decision = DecisionEngine(Objective(primary_metric="tpot_ms"), DecisionConfig(variant_top_k=2))
        variants = decision.rank_variants(OptimizationState(state_id="state", model_id="unit"), profile, registry)

        by_family = {}
        for variant in variants:
            by_family.setdefault(variant.family, []).append(variant.candidate.id)

        self.assertEqual(by_family["copy_cast"], ["memory.fast", "memory.medium"])
        self.assertNotIn("memory.slow", {variant.candidate.id for variant in variants})
        self.assertLessEqual(max(variant.rank for variant in variants if variant.family == "copy_cast"), 1)

    def test_decision_engine_caps_variant_top_k_and_beam_width(self):
        scenario = Scenario(model_name="unit")
        profile = ProfileReport(
            scenario=scenario,
            metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            hotspots=[
                Hotspot("copy_cast", 0.6),
                Hotspot("attention", 0.5),
                Hotspot("rmsnorm", 0.4),
                Hotspot("rotary", 0.3),
            ],
        )
        registry = [
            Candidate("memory.a", "Memory A", "memory", "copy_cast", Phase.E2E, "memory.a", expected_local_speedup=2.0, risk=0.1, cost=0.1),
            Candidate("memory.b", "Memory B", "memory", "copy_cast", Phase.E2E, "memory.b", expected_local_speedup=1.9, risk=0.1, cost=0.1),
            Candidate("memory.c", "Memory C", "memory", "copy_cast", Phase.E2E, "memory.c", expected_local_speedup=1.8, risk=0.1, cost=0.1),
            Candidate("memory.d", "Memory D", "memory", "copy_cast", Phase.E2E, "memory.d", expected_local_speedup=1.7, risk=0.1, cost=0.1),
            Candidate("attention.a", "Attention A", "attention", "attention", Phase.E2E, "attention.a", expected_local_speedup=1.8, risk=0.1, cost=0.1),
            Candidate("operator.rms", "RMS", "operator", "rmsnorm", Phase.E2E, "operator.rms", expected_local_speedup=1.8, risk=0.1, cost=0.1),
            Candidate("operator.rope", "RoPE", "operator", "rotary", Phase.E2E, "operator.rope", expected_local_speedup=1.8, risk=0.1, cost=0.1),
        ]
        decision = DecisionEngine(
            Objective(primary_metric="tpot_ms"),
            DecisionConfig(variant_top_k=99, beam_width=99, enable_beam_search=True, max_combination_size=3),
        )
        variants = decision.rank_variants(OptimizationState(state_id="state", model_id="unit"), profile, registry)
        memory_variants = [variant for variant in variants if variant.family == "copy_cast"]
        beam = decision.build_beam(variants, OptimizationState(state_id="state", model_id="unit"))

        self.assertEqual(len(memory_variants), 3)
        self.assertLessEqual(len(beam), 2)
        self.assertTrue(any(plan.truncated for plan in beam))

    def test_decision_engine_beam_filters_conflicts_and_dependencies(self):
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        copy = Candidate(
            "memory.copy",
            "Copy",
            "memory",
            "copy_cast",
            Phase.E2E,
            "memory.copy",
            expected_local_speedup=2.0,
            risk=0.1,
            cost=0.1,
            prerequisites=("device:npu",),
        )
        fused = Candidate(
            "attention.fused",
            "Fused Attention",
            "attention",
            "attention",
            Phase.E2E,
            "attention.fused",
            expected_local_speedup=2.0,
            risk=0.1,
            cost=0.1,
            dependencies=("attention.layout",),
            conflicts=("graph.compile",),
        )
        layout = Candidate(
            "attention.layout",
            "Attention Layout",
            "attention",
            "attention",
            Phase.E2E,
            "attention.layout",
            expected_local_speedup=1.7,
            risk=0.1,
            cost=0.1,
            strategy_target="attention_layout",
        )
        compile_candidate = Candidate(
            "graph.compile",
            "Compile",
            "graph",
            "graph_rewrite",
            Phase.E2E,
            "graph.compile",
            expected_local_speedup=1.7,
            risk=0.1,
            cost=0.1,
            conflicts=("attention.fused",),
        )
        decision = DecisionEngine(Objective(primary_metric="tpot_ms"), DecisionConfig(enable_beam_search=True, beam_width=2, max_combination_size=3))
        variants = (
            Variant("copy_cast:memory.copy", "copy_cast", copy, score=0.40, expected_gain=0.20),
            Variant("attention_layout:attention.layout", "attention_layout", layout, score=0.30, expected_gain=0.15),
            Variant("attention:attention.fused", "attention", fused, score=0.50, expected_gain=0.25),
            Variant("graph_rewrite:graph.compile", "graph_rewrite", compile_candidate, score=0.35, expected_gain=0.12),
        )
        beam = decision.build_beam(variants, state, initial_states=(BeamState("kept_layout", variants=(variants[1],), score=0.30, expected_gain=0.15),))
        candidate_sets = {frozenset(plan.beam_state.candidate_ids) for plan in beam}

        self.assertTrue(any({"attention.layout", "attention.fused"} <= candidate_set for candidate_set in candidate_sets))
        self.assertFalse(any({"attention.fused", "graph.compile"} <= candidate_set for candidate_set in candidate_sets))
        self.assertTrue(
            any(item["candidate_id"] == "graph.compile" or item["candidate_id"] == "attention.fused" for plan in beam for item in plan.rejected)
        )

    def test_decision_engine_beam_plan_uses_combination_metadata(self):
        scenario = Scenario(model_name="unit")
        analysis = AnalysisReport(
            profile_id="unit",
            scenario=scenario,
            metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            hotspots=(Hotspot("copy_cast", 0.6), Hotspot("attention", 0.5)),
            bottlenecks=(
                Bottleneck("copy_cast", Phase.E2E, 0.6, 0.9, ("copy",), ("copy_cast_cleanup",)),
                Bottleneck("attention", Phase.E2E, 0.5, 0.9, ("attention",), ("mask_cache",)),
            ),
            facts=frozenset({"device:npu"}),
        )
        registry = [
            Candidate("memory.copy", "Copy", "memory", "copy_cast", Phase.E2E, "memory.copy", expected_local_speedup=2.0, risk=0.1, cost=0.1, tags=("copy_cast_cleanup",)),
            Candidate("attention.mask", "Mask", "attention", "attention", Phase.E2E, "attention.mask", expected_local_speedup=2.0, risk=0.1, cost=0.1, tags=("mask_cache",)),
        ]
        decision = DecisionEngine(Objective(primary_metric="tpot_ms"), DecisionConfig(enable_beam_search=True, beam_width=2))
        plan = decision.propose_next_from_analysis(OptimizationState(state_id="state", model_id="unit"), analysis, registry)

        self.assertIsNotNone(plan)
        self.assertEqual(plan.experiment_kind, "combination")
        self.assertEqual({candidate.id for candidate in plan.candidates}, {"memory.copy", "attention.mask"})
        self.assertEqual(len(plan.variants), 2)
        self.assertIsNotNone(plan.beam_state)
        self.assertIsNotNone(plan.combination)

    def test_optimization_pipeline_keeps_improving_candidate(self):
        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=0.01, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        registry = [
            Candidate("memory.copy", "Copy cleanup", "memory", "copy_cast", Phase.E2E, "memory:copy", expected_local_speedup=2.0, risk=0.1, cost=0.1),
        ]
        profiles = iter([
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 9.0, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.3)]),
        ])
        records = []
        pipeline = OptimizationPipeline(
            scenario=scenario,
            objective=objective,
            state=state,
            decision=DecisionEngine(objective),
            registry=registry,
            workspace=Path(tempfile.mkdtemp()),
            profile_fn=lambda: next(profiles),
            apply_fn=lambda plan: {"candidate": plan.candidates[0].id},
            revert_fn=lambda handle: records.append(("revert", handle)),
            verify_fn=lambda: (True, {"cosine": Metric("cosine", 1.0, "", Direction.HIGHER_IS_BETTER)}),
            record_fn=lambda experiment, next_state: records.append(("record", experiment.id, list(next_state.applied_candidates))),
        )
        final_state = pipeline.run()
        self.assertIn("memory.copy", final_state.applied_candidates)
        self.assertFalse(any(item[0] == "revert" for item in records))

    def test_optimization_pipeline_keeps_beam_combination_and_records_variants(self):
        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        registry = [
            Candidate("memory.copy", "Copy cleanup", "memory", "copy_cast", Phase.E2E, "memory.copy", expected_local_speedup=2.0, risk=0.1, cost=0.1, tags=("copy_cast_cleanup",)),
            Candidate("attention.mask", "Mask cache", "attention", "attention", Phase.E2E, "attention.mask", expected_local_speedup=2.0, risk=0.1, cost=0.1, tags=("mask_cache",)),
        ]
        before_analysis = AnalysisReport(
            profile_id="before",
            scenario=scenario,
            metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            hotspots=(Hotspot("copy_cast", 0.6), Hotspot("attention", 0.5)),
            bottlenecks=(
                Bottleneck("copy_cast", Phase.E2E, 0.6, 0.95, ("copy",), ("copy_cast_cleanup",)),
                Bottleneck("attention", Phase.E2E, 0.5, 0.90, ("mask",), ("mask_cache",)),
            ),
        )
        after_analysis = AnalysisReport(
            profile_id="after",
            scenario=scenario,
            metrics={"tpot_ms": Metric("tpot_ms", 8.0, "ms", Direction.LOWER_IS_BETTER)},
            hotspots=(Hotspot("copy_cast", 0.2), Hotspot("attention", 0.2)),
        )
        applied_plans = []
        records = []
        pipeline = OptimizationPipeline(
            scenario=scenario,
            objective=objective,
            state=state,
            decision=DecisionEngine(objective, DecisionConfig(enable_beam_search=True, beam_width=2)),
            registry=registry,
            workspace=Path(tempfile.mkdtemp()),
            profile_fn=lambda: self.fail("profile_fn should not be used when analysis_fn is provided"),
            analysis_fn=lambda: before_analysis,
            after_analysis_fn=lambda: after_analysis,
            apply_fn=lambda plan: applied_plans.append(plan) or {"plan_id": plan.id},
            revert_fn=lambda handle: self.fail("kept combination should not revert"),
            verify_fn=lambda: (True, {}),
            record_fn=lambda experiment, next_state: records.append(experiment.to_dict()),
        )
        final_state = pipeline.run()
        result = [item for item in records if item["result"] is not None][0]["result"]

        self.assertEqual(set(final_state.applied_candidates), {"memory.copy", "attention.mask"})
        self.assertEqual(applied_plans[0].experiment_kind, "combination")
        self.assertEqual(result["verdict"], "keep")
        self.assertEqual(result["artifacts"]["experiment_kind"], "combination")
        self.assertEqual(set(result["artifacts"]["variant_ids"]), {"copy_cast:memory.copy", "attention:attention.mask"})
        self.assertEqual(result["candidate_ids"], ["memory.copy", "attention.mask"])

    def test_optimization_pipeline_moves_on_beam_combination_without_polluting_best_state(self):
        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        registry = [
            Candidate("memory.copy", "Copy cleanup", "memory", "copy_cast", Phase.E2E, "memory.copy", expected_local_speedup=2.0, risk=0.1, cost=0.1, tags=("copy_cast_cleanup",)),
            Candidate("attention.mask", "Mask cache", "attention", "attention", Phase.E2E, "attention.mask", expected_local_speedup=2.0, risk=0.1, cost=0.1, tags=("mask_cache",)),
        ]
        before_analysis = AnalysisReport(
            profile_id="before",
            scenario=scenario,
            metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            hotspots=(Hotspot("copy_cast", 0.6), Hotspot("attention", 0.5)),
            bottlenecks=(
                Bottleneck("copy_cast", Phase.E2E, 0.6, 0.95, ("copy",), ("copy_cast_cleanup",)),
                Bottleneck("attention", Phase.E2E, 0.5, 0.90, ("mask",), ("mask_cache",)),
            ),
        )
        after_analysis = AnalysisReport(
            profile_id="after",
            scenario=scenario,
            metrics={"tpot_ms": Metric("tpot_ms", 9.9, "ms", Direction.LOWER_IS_BETTER)},
            hotspots=(Hotspot("copy_cast", 0.6), Hotspot("attention", 0.5)),
        )
        reverted = []
        records = []
        pipeline = OptimizationPipeline(
            scenario=scenario,
            objective=objective,
            state=state,
            decision=DecisionEngine(objective, DecisionConfig(enable_beam_search=True, beam_width=2)),
            registry=registry,
            workspace=Path(tempfile.mkdtemp()),
            profile_fn=lambda: self.fail("profile_fn should not be used when analysis_fn is provided"),
            analysis_fn=lambda: before_analysis,
            after_analysis_fn=lambda: after_analysis,
            apply_fn=lambda plan: plan.id,
            revert_fn=lambda handle: reverted.append(handle),
            verify_fn=lambda: (True, {}),
            record_fn=lambda experiment, next_state: records.append(experiment.to_dict()),
        )
        final_state = pipeline.run()
        result = [item for item in records if item["result"] is not None][0]["result"]

        self.assertEqual(set(final_state.moved_on_candidates), {"memory.copy", "attention.mask"})
        self.assertEqual(final_state.applied_candidates, [])
        self.assertEqual(reverted, [result["artifacts"]["apply_handle"]])
        self.assertEqual(result["verdict"], "move_on")
        self.assertEqual(result["artifacts"]["experiment_kind"], "combination")

    def test_optimization_pipeline_reverts_beam_combination_on_correctness_failure(self):
        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        registry = [
            Candidate("memory.copy", "Copy cleanup", "memory", "copy_cast", Phase.E2E, "memory.copy", expected_local_speedup=2.0, risk=0.1, cost=0.1, tags=("copy_cast_cleanup",)),
            Candidate("attention.mask", "Mask cache", "attention", "attention", Phase.E2E, "attention.mask", expected_local_speedup=2.0, risk=0.1, cost=0.1, tags=("mask_cache",)),
        ]
        before_analysis = AnalysisReport(
            profile_id="before",
            scenario=scenario,
            metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            hotspots=(Hotspot("copy_cast", 0.6), Hotspot("attention", 0.5)),
            bottlenecks=(
                Bottleneck("copy_cast", Phase.E2E, 0.6, 0.95, ("copy",), ("copy_cast_cleanup",)),
                Bottleneck("attention", Phase.E2E, 0.5, 0.90, ("mask",), ("mask_cache",)),
            ),
        )
        analysis_calls = []
        reverted = []
        records = []

        def after_analysis_fn():
            analysis_calls.append("after")
            return before_analysis

        pipeline = OptimizationPipeline(
            scenario=scenario,
            objective=objective,
            state=state,
            decision=DecisionEngine(objective, DecisionConfig(enable_beam_search=True, beam_width=2)),
            registry=registry,
            workspace=Path(tempfile.mkdtemp()),
            profile_fn=lambda: self.fail("profile_fn should not be used when analysis_fn is provided"),
            analysis_fn=lambda: before_analysis,
            after_analysis_fn=after_analysis_fn,
            apply_fn=lambda plan: plan.id,
            revert_fn=lambda handle: reverted.append(handle),
            verify_fn=lambda: (False, {"cosine": Metric("cosine", 0.1, "", Direction.HIGHER_IS_BETTER)}),
            record_fn=lambda experiment, next_state: records.append(experiment.to_dict()),
        )
        final_state = pipeline.run()
        result = [item for item in records if item["result"] is not None][0]["result"]

        self.assertEqual(set(final_state.reverted_candidates), {"memory.copy", "attention.mask"})
        self.assertEqual(final_state.applied_candidates, [])
        self.assertEqual(reverted, [result["artifacts"]["apply_handle"]])
        self.assertEqual(analysis_calls, [])
        self.assertEqual(result["verdict"], "revert")
        self.assertEqual(result["failure_stage"], "verify")
        self.assertEqual(result["artifacts"]["experiment_kind"], "combination")

    def test_optimization_pipeline_can_plan_from_analysis_report(self):
        scenario = Scenario(model_name="unit", output_len=16)
        objective = Objective(primary_metric="tpot_ms", min_gain=0.01, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        registry = [
            Candidate(
                "attention.fused",
                "Fused Attention",
                "attention",
                "attention",
                Phase.DECODE,
                "attention:fused",
                expected_local_speedup=2.0,
                risk=0.1,
                cost=0.1,
                tags=("fused_attention",),
            ),
        ]
        before_analysis = AnalysisReport(
            profile_id="before",
            scenario=scenario,
            metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER, phase=Phase.DECODE)},
            hotspots=(Hotspot("attention", 0.5, Phase.DECODE),),
            bottlenecks=(Bottleneck("attention_decode", Phase.DECODE, 0.5, 0.9, ("attention 50%",), ("fused_attention",)),),
            facts=frozenset({"phase:decode_seen"}),
        )
        after_analysis = AnalysisReport(
            profile_id="after",
            scenario=scenario,
            metrics={"tpot_ms": Metric("tpot_ms", 8.5, "ms", Direction.LOWER_IS_BETTER, phase=Phase.DECODE)},
            hotspots=(Hotspot("attention", 0.3, Phase.DECODE),),
            bottlenecks=(Bottleneck("attention_decode", Phase.DECODE, 0.3, 0.8, ("attention 30%",), ("fused_attention",)),),
            facts=frozenset({"phase:decode_seen"}),
        )
        applied = []
        pipeline = OptimizationPipeline(
            scenario=scenario,
            objective=objective,
            state=state,
            decision=DecisionEngine(objective),
            registry=registry,
            workspace=Path(tempfile.mkdtemp()),
            profile_fn=lambda: self.fail("profile_fn should not be used when analysis_fn is provided"),
            apply_fn=lambda plan: applied.append(plan.reason) or plan.candidates[0].id,
            revert_fn=lambda handle: None,
            verify_fn=lambda: (True, {}),
            record_fn=lambda experiment, next_state: None,
            analysis_fn=lambda: before_analysis,
            after_analysis_fn=lambda: after_analysis,
        )
        final_state = pipeline.run()
        self.assertIn("attention.fused", final_state.applied_candidates)
        self.assertIn("bottleneck=attention_decode", applied[0])

    def test_optimization_pipeline_records_dispatch_plan_handle_artifacts(self):
        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=0.01, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        candidate = get_candidate("memory.copy_cast_cleanup")
        profiles = iter([
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 8.5, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.2)]),
        ])
        records = []
        with tempfile.TemporaryDirectory() as tmp:
            dispatcher = ActionDispatcher()
            context = ActionContext(repo_dir=Path(tmp), workspace=Path(tmp) / "workspace")
            pipeline = OptimizationPipeline(
                scenario=scenario,
                objective=objective,
                state=state,
                decision=DecisionEngine(objective),
                registry=[candidate],
                workspace=Path(tmp) / "pipeline",
                profile_fn=lambda: next(profiles),
                apply_fn=build_dispatch_apply_fn(dispatcher, context, dry_run=True),
                revert_fn=build_dispatch_revert_fn(dispatcher, context),
                verify_fn=lambda: (True, {}),
                record_fn=lambda experiment, next_state: records.append(experiment.to_dict()),
            )
            final_state = pipeline.run()

        self.assertIn("memory.copy_cast_cleanup", final_state.applied_candidates)
        result_records = [item for item in records if item["result"] is not None]
        self.assertEqual(len(result_records), 1)
        artifacts = result_records[0]["result"]["artifacts"]
        self.assertEqual(artifacts["plan_handle"]["handles"][0]["action_id"], "memory.copy_cast_cleanup")
        self.assertEqual(artifacts["plan_handle"]["handles"][0]["status"], "planned")
        json.dumps(result_records[0])

    def test_optimization_pipeline_moves_on_low_gain_candidate_and_reverts_patch(self):
        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        registry = [
            Candidate("memory.copy", "Copy cleanup", "memory", "copy_cast", Phase.E2E, "memory:copy", expected_local_speedup=2.0, risk=0.1, cost=0.1),
        ]
        profiles = iter([
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 9.9, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
        ])
        reverted = []
        pipeline = OptimizationPipeline(
            scenario=scenario,
            objective=objective,
            state=state,
            decision=DecisionEngine(objective),
            registry=registry,
            workspace=Path(tempfile.mkdtemp()),
            profile_fn=lambda: next(profiles),
            apply_fn=lambda plan: plan.candidates[0].id,
            revert_fn=lambda handle: reverted.append(handle),
            verify_fn=lambda: (True, {}),
            record_fn=lambda experiment, next_state: None,
        )
        final_state = pipeline.run()
        self.assertIn("memory.copy", final_state.moved_on_candidates)
        self.assertEqual(reverted, ["memory.copy"])

    def test_optimization_pipeline_keeps_real_copy_cast_patch_and_records_handle(self):
        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        candidate = get_candidate("memory.copy_cast_cleanup")
        profiles = iter([
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 8.5, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.2)]),
        ])
        records = []
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "model.py"
            target.write_text("x = tensor.to('npu')\n")
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "memory.copy_cast_cleanup.patch"
            patch.write_text(
                """diff --git a/model.py b/model.py
--- a/model.py
+++ b/model.py
@@ -1 +1 @@
-x = tensor.to('npu')
+x = tensor
"""
            )
            dispatcher = ActionDispatcher()
            context = ActionContext(
                repo_dir=repo,
                workspace=Path(tmp) / "workspace",
                metadata={"patches": {"memory.copy_cast_cleanup": str(patch)}},
            )
            pipeline = OptimizationPipeline(
                scenario=scenario,
                objective=objective,
                state=state,
                decision=DecisionEngine(objective),
                registry=[candidate],
                workspace=Path(tmp) / "pipeline",
                profile_fn=lambda: next(profiles),
                apply_fn=build_dispatch_apply_fn(dispatcher, context, dry_run=False),
                revert_fn=build_dispatch_revert_fn(dispatcher, context),
                verify_fn=lambda: (True, {}),
                record_fn=lambda experiment, next_state: records.append(experiment.to_dict()),
            )
            final_state = pipeline.run()

            self.assertEqual(target.read_text(), "x = tensor\n")
            result_records = [item for item in records if item["result"] is not None]
            artifacts = result_records[0]["result"]["artifacts"]

        self.assertIn("memory.copy_cast_cleanup", final_state.applied_candidates)
        handle = artifacts["plan_handle"]["handles"][0]
        self.assertEqual(handle["status"], "applied")
        self.assertTrue(handle["reversible"])
        self.assertIn("patch_file", handle["artifacts"])
        self.assertIn("backup_dir", handle["artifacts"])
        self.assertEqual(handle["artifacts"]["modified_files"], "model.py")
        self.assertEqual(handle["final_status"], "kept")
        json.dumps(result_records[0])

    def test_optimization_pipeline_moves_on_real_copy_cast_patch_and_reverts(self):
        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        candidate = get_candidate("memory.copy_cast_cleanup")
        profiles = iter([
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 9.9, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
        ])
        records = []
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "model.py"
            target.write_text("x = tensor.to('npu')\n")
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "memory.copy_cast_cleanup.patch"
            patch.write_text(
                """diff --git a/model.py b/model.py
--- a/model.py
+++ b/model.py
@@ -1 +1 @@
-x = tensor.to('npu')
+x = tensor
"""
            )
            dispatcher = ActionDispatcher()
            context = ActionContext(
                repo_dir=repo,
                workspace=Path(tmp) / "workspace",
                metadata={"patches": {"memory.copy_cast_cleanup": str(patch)}},
            )
            pipeline = OptimizationPipeline(
                scenario=scenario,
                objective=objective,
                state=state,
                decision=DecisionEngine(objective),
                registry=[candidate],
                workspace=Path(tmp) / "pipeline",
                profile_fn=lambda: next(profiles),
                apply_fn=build_dispatch_apply_fn(dispatcher, context, dry_run=False),
                revert_fn=build_dispatch_revert_fn(dispatcher, context),
                verify_fn=lambda: (True, {}),
                record_fn=lambda experiment, next_state: records.append(experiment.to_dict()),
            )
            final_state = pipeline.run()

            self.assertEqual(target.read_text(), "x = tensor.to('npu')\n")
            result_records = [item for item in records if item["result"] is not None]
            artifacts = result_records[0]["result"]["artifacts"]

        self.assertIn("memory.copy_cast_cleanup", final_state.moved_on_candidates)
        self.assertEqual(artifacts["plan_handle"]["handles"][0]["status"], "applied")
        self.assertEqual(artifacts["plan_handle"]["handles"][0]["final_status"], "reverted")
        self.assertEqual(artifacts["plan_handle"]["handles"][0]["artifacts"]["modified_files"], "model.py")

    def test_optimization_pipeline_records_move_on_revert_failure_and_stops(self):
        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=3)
        state = OptimizationState(state_id="state", model_id="unit")
        registry = [
            Candidate("memory.copy", "Copy cleanup", "memory", "copy_cast", Phase.E2E, "memory:copy", expected_local_speedup=2.0, risk=0.1, cost=0.1),
        ]
        profiles = iter([
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 9.9, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 9.9, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
        ])
        records = []
        apply_calls = []

        def apply_fn(plan):
            apply_calls.append(plan.id)
            return PlanHandle(
                plan_id=plan.id,
                handles=(
                    ActionDispatcher().apply_candidate(
                        get_candidate("memory.copy_cast_cleanup"),
                        ActionContext(repo_dir=Path(tempfile.mkdtemp()), workspace=Path(tempfile.mkdtemp())),
                        dry_run=True,
                    ),
                ),
            )

        pipeline = OptimizationPipeline(
            scenario=scenario,
            objective=objective,
            state=state,
            decision=DecisionEngine(objective),
            registry=registry,
            workspace=Path(tempfile.mkdtemp()),
            profile_fn=lambda: next(profiles),
            apply_fn=apply_fn,
            revert_fn=lambda handle: (_ for _ in ()).throw(RuntimeError("backup missing")),
            verify_fn=lambda: (True, {}),
            record_fn=lambda experiment, next_state: records.append(experiment.to_dict()),
        )
        final_state = pipeline.run()

        result_records = [item for item in records if item["result"] is not None]
        result = result_records[0]["result"]
        handle = result["artifacts"]["plan_handle"]["handles"][0]
        self.assertEqual(len(apply_calls), 1)
        self.assertIn("memory.copy", final_state.moved_on_candidates)
        self.assertEqual(final_state.status, "blocked")
        self.assertEqual(result["verdict"], "move_on")
        self.assertIn("revert failed", result["error"])
        self.assertEqual(result["revert_error"], "backup missing")
        self.assertEqual(handle["final_status"], "revert_failed")
        self.assertEqual(handle["revert_error"], "backup missing")

    def test_optimization_pipeline_records_correctness_revert_failure(self):
        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        candidate = get_candidate("memory.copy_cast_cleanup")
        profiles = iter([
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
        ])
        records = []
        with tempfile.TemporaryDirectory() as tmp:
            dispatcher = ActionDispatcher()
            context = ActionContext(repo_dir=Path(tmp), workspace=Path(tmp) / "workspace")
            pipeline = OptimizationPipeline(
                scenario=scenario,
                objective=objective,
                state=state,
                decision=DecisionEngine(objective),
                registry=[candidate],
                workspace=Path(tmp) / "pipeline",
                profile_fn=lambda: next(profiles),
                apply_fn=build_dispatch_apply_fn(dispatcher, context, dry_run=True),
                revert_fn=lambda handle: (_ for _ in ()).throw(RuntimeError("cannot restore backup")),
                verify_fn=lambda: (False, {}),
                record_fn=lambda experiment, next_state: records.append(experiment.to_dict()),
            )
            final_state = pipeline.run()

        result_records = [item for item in records if item["result"] is not None]
        result = result_records[0]["result"]
        handle = result["artifacts"]["plan_handle"]["handles"][0]
        self.assertIn("memory.copy_cast_cleanup", final_state.reverted_candidates)
        self.assertEqual(final_state.status, "blocked")
        self.assertFalse(result["correctness_pass"])
        self.assertEqual(result["verdict"], "revert")
        self.assertEqual(result["verdict_reason"], "correctness failed")
        self.assertEqual(result["failure_stage"], "revert")
        self.assertEqual(result["failure_scope"], "safety")
        self.assertFalse(result["retryable"])
        self.assertEqual(result["revert_error"], "cannot restore backup")
        self.assertIn("revert failed", result["error"])
        self.assertEqual(handle["final_status"], "revert_failed")
        self.assertEqual(handle["revert_error"], "cannot restore backup")

    def test_optimization_pipeline_calls_measure_only_after_correctness_passes(self):
        scenario = Scenario(model_name="unit")
        candidate = get_candidate("memory.copy_cast_cleanup")
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        profiles = iter([
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 8.0, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.2)]),
        ])
        calls = []
        pipeline = OptimizationPipeline(
            scenario=scenario,
            objective=Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1),
            state=state,
            decision=DecisionEngine(Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)),
            registry=[candidate],
            workspace=Path(tempfile.mkdtemp()),
            profile_fn=lambda: next(profiles),
            apply_fn=lambda plan: plan.id,
            revert_fn=lambda handle: None,
            verify_fn=lambda: calls.append("verify") or (True, {}),
            measure_fn=lambda: calls.append("measure"),
            record_fn=lambda experiment, next_state: None,
        )
        pipeline.run()
        self.assertEqual(calls, ["verify", "measure"])

    def test_optimization_pipeline_records_separate_before_after_analysis_sources(self):
        scenario = Scenario(model_name="unit")
        candidate = get_candidate("memory.copy_cast_cleanup")
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        records = []
        pipeline = OptimizationPipeline(
            scenario=scenario,
            objective=Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1),
            state=state,
            decision=DecisionEngine(Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)),
            registry=[candidate],
            workspace=Path(tempfile.mkdtemp()),
            profile_fn=lambda: self.fail("profile_fn should not be used when analysis functions are installed"),
            analysis_fn=lambda: AnalysisReport(
                profile_id="before",
                scenario=scenario,
                metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
                hotspots=(Hotspot("copy_cast", 0.5),),
                bottlenecks=(Bottleneck("copy_cast", Phase.E2E, 0.5, 0.95, ("controlled smoke",), ("copy_cast_cleanup",)),),
                facts=frozenset({"device:npu"}),
                source=AnalysisSource(stage="before", run_dir="/runs/before"),
            ),
            after_analysis_fn=lambda: AnalysisReport(
                profile_id="after",
                scenario=scenario,
                metrics={"tpot_ms": Metric("tpot_ms", 8.0, "ms", Direction.LOWER_IS_BETTER)},
                hotspots=(Hotspot("copy_cast", 0.1),),
                facts=frozenset({"device:npu"}),
                source=AnalysisSource(stage="after", run_dir="/runs/after"),
            ),
            apply_fn=lambda plan: plan.id,
            revert_fn=lambda handle: None,
            verify_fn=lambda: (True, {}),
            measure_fn=lambda: None,
            record_fn=lambda experiment, next_state: records.append(experiment.to_dict()),
        )
        pipeline.run()

        result_records = [item for item in records if item["result"] is not None]
        result = result_records[0]["result"]
        self.assertEqual(result["verdict"], "keep")
        self.assertEqual(result["artifacts"]["before_analysis_source"]["run_dir"], "/runs/before")
        self.assertEqual(result["artifacts"]["after_analysis_source"]["run_dir"], "/runs/after")

    def test_optimization_pipeline_skips_measure_when_correctness_fails(self):
        scenario = Scenario(model_name="unit")
        candidate = get_candidate("memory.copy_cast_cleanup")
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        profiles = iter([
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
        ])
        calls = []
        records = []
        pipeline = OptimizationPipeline(
            scenario=scenario,
            objective=Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1),
            state=state,
            decision=DecisionEngine(Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)),
            registry=[candidate],
            workspace=Path(tempfile.mkdtemp()),
            profile_fn=lambda: next(profiles),
            apply_fn=lambda plan: plan.id,
            revert_fn=lambda handle: None,
            verify_fn=lambda: calls.append("verify") or (False, {}),
            measure_fn=lambda: calls.append("measure"),
            record_fn=lambda experiment, next_state: None,
        )
        pipeline.run()
        self.assertEqual(calls, ["verify"])

    def test_optimization_pipeline_reverts_when_measure_fails(self):
        scenario = Scenario(model_name="unit")
        candidate = get_candidate("memory.copy_cast_cleanup")
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        profiles = iter([
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 9.0, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
        ])
        records = []
        reverted = []
        apply_calls = []
        pipeline = OptimizationPipeline(
            scenario=scenario,
            objective=Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=2),
            state=state,
            decision=DecisionEngine(Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)),
            registry=[candidate],
            workspace=Path(tempfile.mkdtemp()),
            profile_fn=lambda: next(profiles),
            apply_fn=lambda plan: apply_calls.append(plan.id) or plan.id,
            revert_fn=lambda handle: reverted.append(handle),
            verify_fn=lambda: (True, {}),
            measure_fn=lambda: (_ for _ in ()).throw(RuntimeError("benchmark timeout")),
            record_fn=lambda experiment, next_state: records.append(experiment.to_dict()),
        )
        final_state = pipeline.run()

        result_records = [item for item in records if item["result"] is not None]
        result = result_records[0]["result"]
        self.assertEqual(len(apply_calls), 1)
        self.assertEqual(len(reverted), 1)
        self.assertEqual(result["verdict"], "revert")
        self.assertEqual(result["verdict_reason"], "measurement failed: benchmark timeout")
        self.assertEqual(result["measure_error"], "benchmark timeout")
        self.assertEqual(result["failure_stage"], "measure")
        self.assertEqual(result["failure_scope"], "infrastructure")
        self.assertTrue(result["retryable"])
        self.assertFalse(result["after_metrics_valid"])
        self.assertEqual(result["after_metrics_source"], "before_metrics_fallback")
        self.assertIn("measurement failed", result["error"])
        self.assertIn("memory.copy_cast_cleanup", final_state.reverted_candidates)

    def test_optimization_pipeline_records_measure_and_revert_failure(self):
        scenario = Scenario(model_name="unit")
        candidate = get_candidate("memory.copy_cast_cleanup")
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        profiles = iter([
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
        ])
        records = []
        pipeline = OptimizationPipeline(
            scenario=scenario,
            objective=Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1),
            state=state,
            decision=DecisionEngine(Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)),
            registry=[candidate],
            workspace=Path(tempfile.mkdtemp()),
            profile_fn=lambda: next(profiles),
            apply_fn=lambda plan: PlanHandle(plan.id, (ActionDispatcher().apply_candidate(candidate, ActionContext(repo_dir=Path(tempfile.mkdtemp()), workspace=Path(tempfile.mkdtemp())), dry_run=True),)),
            revert_fn=lambda handle: (_ for _ in ()).throw(RuntimeError("cannot restore after measure failure")),
            verify_fn=lambda: (True, {}),
            measure_fn=lambda: (_ for _ in ()).throw(RuntimeError("benchmark timeout")),
            record_fn=lambda experiment, next_state: records.append(experiment.to_dict()),
        )
        final_state = pipeline.run()

        result_records = [item for item in records if item["result"] is not None]
        result = result_records[0]["result"]
        handle = result["artifacts"]["plan_handle"]["handles"][0]
        self.assertEqual(final_state.status, "blocked")
        self.assertEqual(result["measure_error"], "benchmark timeout")
        self.assertEqual(result["revert_error"], "cannot restore after measure failure")
        self.assertEqual(result["failure_stage"], "revert")
        self.assertEqual(result["failure_scope"], "safety")
        self.assertFalse(result["retryable"])
        self.assertIn("measurement failed", result["error"])
        self.assertIn("revert failed", result["error"])
        self.assertEqual(handle["final_status"], "revert_failed")
        self.assertEqual(handle["revert_error"], "cannot restore after measure failure")

    def test_optimization_pipeline_reverts_when_after_analysis_fails(self):
        scenario = Scenario(model_name="unit")
        candidate = get_candidate("memory.copy_cast_cleanup")
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        before_calls = 0

        def analysis_fn():
            nonlocal before_calls
            before_calls += 1
            return AnalysisReport(
                profile_id="before",
                scenario=scenario,
                metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
                hotspots=(Hotspot("copy_cast", 0.5),),
                bottlenecks=(Bottleneck("copy_cast", Phase.E2E, 0.5, 0.95, ("controlled smoke",), ("copy_cast_cleanup",)),),
                facts=frozenset({"device:npu"}),
                source=AnalysisSource(stage="before", run_dir="/runs/before"),
            )

        records = []
        reverted = []
        pipeline = OptimizationPipeline(
            scenario=scenario,
            objective=Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1),
            state=state,
            decision=DecisionEngine(Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)),
            registry=[candidate],
            workspace=Path(tempfile.mkdtemp()),
            profile_fn=lambda: self.fail("profile_fn should not be used when analysis_fn is installed"),
            analysis_fn=analysis_fn,
            after_analysis_fn=lambda: (_ for _ in ()).throw(RuntimeError("after artifact missing")),
            apply_fn=lambda plan: plan.id,
            revert_fn=lambda handle: reverted.append(handle),
            verify_fn=lambda: (True, {}),
            measure_fn=lambda: None,
            record_fn=lambda experiment, next_state: records.append(experiment.to_dict()),
        )
        final_state = pipeline.run()

        result_records = [item for item in records if item["result"] is not None]
        result = result_records[0]["result"]
        self.assertEqual(before_calls, 1)
        self.assertEqual(len(reverted), 1)
        self.assertEqual(result["verdict"], "revert")
        self.assertEqual(result["analysis_after_error"], "after artifact missing")
        self.assertEqual(result["failure_stage"], "analysis_after")
        self.assertEqual(result["failure_scope"], "infrastructure")
        self.assertTrue(result["retryable"])
        self.assertFalse(result["after_metrics_valid"])
        self.assertEqual(result["after_metrics_source"], "before_metrics_fallback")
        self.assertEqual(result["artifacts"]["before_analysis_source"]["run_dir"], "/runs/before")
        self.assertNotIn("after_analysis_source", result["artifacts"])
        self.assertIn("after analysis failed", result["error"])
        self.assertIn("memory.copy_cast_cleanup", final_state.reverted_candidates)

    def test_optimization_pipeline_skips_verify_and_measure_when_apply_fails(self):
        scenario = Scenario(model_name="unit")
        candidate = get_candidate("memory.copy_cast_cleanup")
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        profiles = iter([
            ProfileReport(scenario, {"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)}, [Hotspot("copy_cast", 0.5)]),
        ])
        calls = []
        records = []
        pipeline = OptimizationPipeline(
            scenario=scenario,
            objective=Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1),
            state=state,
            decision=DecisionEngine(Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)),
            registry=[candidate],
            workspace=Path(tempfile.mkdtemp()),
            profile_fn=lambda: next(profiles),
            apply_fn=lambda plan: (_ for _ in ()).throw(RuntimeError("apply failed")),
            revert_fn=lambda handle: calls.append("revert"),
            verify_fn=lambda: calls.append("verify") or (True, {}),
            measure_fn=lambda: calls.append("measure"),
            record_fn=lambda experiment, next_state: records.append(experiment.to_dict()),
        )
        pipeline.run()
        self.assertEqual(calls, [])
        result_records = [item for item in records if item["result"] is not None]
        result = result_records[0]["result"]
        self.assertEqual(result["failure_stage"], "apply")
        self.assertEqual(result["failure_scope"], "infrastructure")
        self.assertTrue(result["retryable"])
        self.assertFalse(result["after_metrics_valid"])


class ExperimentRunnerAssemblyTests(unittest.TestCase):
    def _write_run_artifact_fixture(self, target: Path) -> tuple[str, str]:
        before_name = "experiment_before"
        after_name = "experiment_after"
        target.mkdir()
        (target / "experiments").mkdir()
        (target / ".status.json").write_text(
            json.dumps({"autokernel": {"status": "completed"}}),
            encoding="utf-8",
        )
        (target / "optimization_result.json").write_text(
            json.dumps({
                "model_id": "unit-model",
                "status": "completed",
                "before": {"latency_s": 10.0},
                "after": {"latency_s": 10.0},
                "optimization": {"best_experiment": before_name},
                "comparison": {"cosine_similarity": 1.0, "correctness": "pass"},
            }),
            encoding="utf-8",
        )
        (target / "optimization_experiments_summary.json").write_text(
            json.dumps({
                "model_id": "unit-model",
                "best_experiment": before_name,
                "experiments": [
                    {"name": before_name, "latency_s": 10.0, "correctness": "pass"},
                    {"name": after_name, "latency_s": 8.0, "correctness": "pass"},
                ],
            }),
            encoding="utf-8",
        )
        (target / "experiments" / f"{before_name}.json").write_text(
            json.dumps({
                "experiment": before_name,
                "trace_summary": {
                    "top_ops_ms": [
                        {"name": "aten::_to_copy", "duration_ms": 900.0},
                        {"name": "aten::to", "duration_ms": 450.0},
                        {"name": "aten::copy_", "duration_ms": 250.0},
                        {"name": "aten::linear", "duration_ms": 1200.0},
                    ],
                },
            }),
            encoding="utf-8",
        )
        (target / "experiments" / f"{after_name}.json").write_text(
            json.dumps({
                "experiment": after_name,
                "trace_summary": {
                    "top_ops_ms": [
                        {"name": "aten::_to_copy", "duration_ms": 120.0},
                        {"name": "aten::to", "duration_ms": 80.0},
                        {"name": "aten::linear", "duration_ms": 1200.0},
                    ],
                },
            }),
            encoding="utf-8",
        )
        model_file = target / "runner" / "model_files" / "__init__.py"
        model_file.parent.mkdir(parents=True)
        model_file.write_text(
            "# Unit model optimization patch variants.\n"
            "ENABLED = False\n",
            encoding="utf-8",
        )
        return before_name, after_name

    def _switch_best_experiment(self, run_dir: Path, experiment_name: str) -> None:
        result_path = run_dir / "optimization_result.json"
        result = json.loads(result_path.read_text())
        result["optimization"]["best_experiment"] = experiment_name
        result_path.write_text(json.dumps(result), encoding="utf-8")

        summary_path = run_dir / "optimization_experiments_summary.json"
        summary = json.loads(summary_path.read_text())
        summary["best_experiment"] = experiment_name
        summary_path.write_text(json.dumps(summary), encoding="utf-8")

    def _set_after_latency(self, run_dir: Path, latency_s: float) -> None:
        result_path = run_dir / "optimization_result.json"
        result = json.loads(result_path.read_text())
        result.setdefault("after", {})["latency_s"] = latency_s
        result_path.write_text(json.dumps(result), encoding="utf-8")

    def test_static_candidate_and_action_registry_are_aligned(self):
        errors = validate_registry()
        self.assertEqual(errors, [])
        candidate = get_candidate("memory.copy_cast_cleanup")
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate.action_id, "memory.copy_cast_cleanup")
        self.assertIn("copy_cast_cleanup", candidate.tags)
        action = get_action(candidate.action_id)
        self.assertIsNotNone(action)
        self.assertEqual(action.owner, "memory")
        self.assertIn(candidate.action_id, all_actions())

        attention_candidate = get_candidate("attention.mask_cache")
        self.assertIsNotNone(attention_candidate)
        attention_action = get_action(attention_candidate.action_id)
        self.assertIsNotNone(attention_action)
        self.assertEqual(attention_action.status, "implemented")

    def test_static_candidate_registry_covers_analyzer_candidate_tags(self):
        candidate_tags = {tag for candidate in all_candidates() for tag in candidate.tags}
        expected_tags = {
            "fused_attention",
            "decode_path",
            "attention_layout",
            "copy_cast_cleanup",
            "dtype_policy",
            "layout_cleanup",
            "paged_cache",
            "cache_layout",
            "kv_cache_quant",
            "allreduce_overlap",
            "allgather_overlap",
            "hccl_tuning",
            "tensor_parallel",
            "fused_swiglu",
            "module_rewrite_mlp",
            "fused_rmsnorm",
            "fused_add_rmsnorm",
            "fused_rope",
            "rotary_cache",
            "custom_kernel",
            "op_replacement",
            "graph_fusion",
            "torch_compile",
            "weight_quant",
            "batching",
            "scheduler",
            "ttft_tpot_policy",
        }
        self.assertEqual(expected_tags - candidate_tags, set())

    def test_candidate_registry_carries_analysis_metadata(self):
        candidates = all_candidates()
        by_id = {candidate.id: candidate for candidate in candidates}
        self.assertIn("memory.copy_cast_cleanup", by_id)
        self.assertIn("attention.attention_layout", by_id)
        self.assertIn("copy_cast_cleanup", by_id["memory.copy_cast_cleanup"].tags)
        self.assertIn("aten::to", by_id["memory.copy_cast_cleanup"].match_tokens)
        self.assertEqual(by_id["attention.attention_layout"].strategy_target, "attention_layout")
        self.assertEqual(by_id["attention.attention_layout"].strategy_priority, 1)

    def test_make_analysis_fn_wraps_analyze_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "experiments").mkdir()
            (root / "optimization_result.json").write_text(json.dumps({
                "model_id": "unit-model",
                "status": "completed",
                "optimization": {"best_experiment": "experiment_001"},
            }))
            (root / "optimization_experiments_summary.json").write_text(json.dumps({"best_experiment": "experiment_001"}))
            (root / ".status.json").write_text(json.dumps({"autokernel": {"status": "completed"}}))
            (root / "experiments" / "experiment_001.json").write_text(json.dumps({
                "experiment": "experiment_001",
                "trace_summary": {"top_ops_ms": [{"name": "aten::_to_copy", "duration_ms": 10.0}]},
            }))
            analysis_fn = make_analysis_fn(run_dir=root, scenario=Scenario(model_name="unit-model"))
            analysis = analysis_fn()
            analysis_dict = analysis.to_dict()
        self.assertEqual(analysis.scenario.model_name, "unit-model")
        self.assertEqual(analysis.hotspots[0].target, "copy_cast")
        self.assertIsNotNone(analysis.source)
        self.assertEqual(analysis.source.run_dir, str(root))
        self.assertEqual(analysis.source.optimization_result_path, str(root / "optimization_result.json"))
        self.assertEqual(analysis_dict["source"]["run_dir"], str(root))

    def test_build_optimization_pipeline_wires_analysis_fn_and_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            root.mkdir()
            (root / "experiments").mkdir()
            (root / "optimization_result.json").write_text(json.dumps({
                "model_id": "unit-model",
                "status": "completed",
                "after": {"tpot_ms": 10.0},
                "optimization": {"best_experiment": "experiment_001"},
            }))
            (root / "optimization_experiments_summary.json").write_text(json.dumps({"best_experiment": "experiment_001"}))
            (root / ".status.json").write_text(json.dumps({"autokernel": {"status": "completed"}}))
            (root / "experiments" / "experiment_001.json").write_text(json.dumps({
                "experiment": "experiment_001",
                "trace_summary": {"top_ops_ms": [{"name": "aten::_to_copy", "duration_ms": 30.0}]},
            }))
            scenario = Scenario(model_name="unit-model")
            objective = Objective(primary_metric="tpot_ms", max_rounds=0)
            pipeline = build_optimization_pipeline(
                run_dir=root,
                scenario=scenario,
                objective=objective,
                workspace=Path(tmp) / "workspace",
                profile_fn=lambda: self.fail("profile_fn should not be used for baseline when analysis_fn is wired"),
                apply_fn=lambda plan: plan.id,
                revert_fn=lambda handle: None,
                verify_fn=lambda: (True, {}),
                record_fn=lambda experiment, next_state: None,
            )
        self.assertEqual(pipeline.scenario.model_name, "unit-model")
        self.assertTrue(pipeline.registry)
        self.assertEqual(pipeline.registry[0].action_id, all_candidates()[0].action_id)

    def test_run_experiment_uses_assembled_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            root.mkdir()
            (root / "experiments").mkdir()
            (root / "optimization_result.json").write_text(json.dumps({
                "model_id": "unit-model",
                "status": "completed",
                "after": {"tpot_ms": 10.0},
                "optimization": {"best_experiment": "experiment_001"},
            }))
            (root / "optimization_experiments_summary.json").write_text(json.dumps({"best_experiment": "experiment_001"}))
            (root / ".status.json").write_text(json.dumps({"autokernel": {"status": "completed"}}))
            (root / "experiments" / "experiment_001.json").write_text(json.dumps({
                "experiment": "experiment_001",
                "trace_summary": {"top_ops_ms": [{"name": "aten::_to_copy", "duration_ms": 50.0}]},
            }))
            scenario = Scenario(model_name="unit-model")
            objective = Objective(primary_metric="tpot_ms", max_rounds=0)
            final_state = run_experiment(
                run_dir=root,
                scenario=scenario,
                objective=objective,
                workspace=Path(tmp) / "workspace",
                profile_fn=lambda: self.fail("profile_fn should not be used for baseline when analysis_fn is wired"),
                apply_fn=lambda plan: plan.id,
                revert_fn=lambda handle: None,
                verify_fn=lambda: (True, {}),
                record_fn=lambda experiment, next_state: None,
            )
        self.assertEqual(final_state.model_id, "unit-model")
        self.assertIsNotNone(final_state.baseline_experiment_id)

    def test_json_experiment_recorder_writes_experiment_result_state_and_latest(self):
        scenario = Scenario(model_name="unit")
        state = OptimizationState(state_id="state", model_id="unit")
        plan = Plan(
            id="plan_unit",
            candidates=(get_candidate("memory.copy_cast_cleanup"),),
            reason="unit",
            expected_gain=0.1,
            expected_risk=0.1,
            expected_cost=0.1,
        )
        experiment = Experiment(
            id="exp_unit",
            parent_state_id="root",
            plan=plan,
            scenario=scenario,
        )
        experiment.result = Result(
            experiment_id="exp_unit",
            candidate_ids=("memory.copy_cast_cleanup",),
            correctness_pass=True,
            correctness_metrics={},
            before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", 8.0, "ms", Direction.LOWER_IS_BETTER)},
            artifacts={"path": Path("/tmp/patch.patch")},
        )
        state.register_experiment(experiment)
        with tempfile.TemporaryDirectory() as tmp:
            recorder = JsonExperimentRecorder(Path(tmp))
            recorder(experiment, state)
            exp_dir = Path(tmp) / "experiments" / "exp_unit"
            result = json.loads((exp_dir / "result.json").read_text())
            state_json = json.loads((exp_dir / "state.json").read_text())
            latest = json.loads((Path(tmp) / "latest_experiment.json").read_text())
            root_state = json.loads((Path(tmp) / "state.json").read_text())
            latest_plan = json.loads((Path(tmp) / "latest_plan.json").read_text())
            patch_points = (Path(tmp) / "reports" / "patch_points.md").read_text()

        self.assertEqual(result["artifacts"]["path"], "/tmp/patch.patch")
        self.assertNotIn("experiments", state_json)
        self.assertEqual(root_state["state_id"], "state")
        self.assertEqual(latest_plan["id"], "plan_unit")
        self.assertEqual(latest["experiment_id"], "exp_unit")
        self.assertEqual(latest["candidate_ids"], ["memory.copy_cast_cleanup"])
        self.assertIn("## memory.copy_cast_cleanup - copy_cast", patch_points)
        self.assertIn("- Status: planned", patch_points)
        self.assertIn("- Verification command: python verify.py", patch_points)

    def test_json_experiment_recorder_can_write_session_layout(self):
        scenario = Scenario(model_name="unit")
        state = OptimizationState(state_id="state", model_id="unit")
        plan = Plan(
            id="plan_unit",
            candidates=(get_candidate("memory.copy_cast_cleanup"),),
            reason="unit",
            expected_gain=0.1,
            expected_risk=0.1,
            expected_cost=0.1,
        )
        experiment = Experiment(
            id="exp_unit",
            parent_state_id="root",
            plan=plan,
            scenario=scenario,
        )
        experiment.result = Result(
            experiment_id="exp_unit",
            candidate_ids=("memory.copy_cast_cleanup",),
            correctness_pass=True,
            correctness_metrics={},
            before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", 8.0, "ms", Direction.LOWER_IS_BETTER)},
        )
        state.register_experiment(experiment)

        with tempfile.TemporaryDirectory() as tmp:
            session_paths = SessionPaths(
                root=Path(tmp) / "model_level_runs",
                model_slug="unit",
                scenario_slug="bs1_in2048_out1_fp16_npu",
                session_id="session_001",
            )
            baseline = Experiment(
                id="exp_baseline",
                parent_state_id="root",
                plan=Plan(
                    id="baseline",
                    candidates=(),
                    reason="baseline profile",
                    expected_gain=0.0,
                    expected_risk=0.0,
                    expected_cost=0.0,
                ),
                scenario=scenario,
            )
            recorder = JsonExperimentRecorder(Path(tmp) / "unused_workspace", session_paths=session_paths)
            recorder(baseline, state)
            recorder(experiment, state)

            exp_paths = session_paths.experiment(
                "exp_unit",
                "memory.copy_cast_cleanup",
                directory_name="exp_unit_memory_copy_cast_cleanup",
            )
            result = json.loads(exp_paths.result_json.read_text())
            state_after = json.loads(exp_paths.state_after_json.read_text())
            latest = json.loads(session_paths.latest_experiment_json.read_text())
            latest_plan = json.loads(session_paths.latest_plan_json.read_text())
            baseline_state = json.loads((session_paths.baseline_dir / "state.json").read_text())
            baseline_experiment_exists = (session_paths.baseline_dir / "experiment.json").exists()
            patch_points = session_paths.patch_points_md.read_text()

        self.assertEqual(result["experiment_id"], "exp_unit")
        self.assertEqual(state_after["state_id"], "state")
        self.assertEqual(latest_plan["id"], "plan_unit")
        self.assertEqual(baseline_state["state_id"], "state")
        self.assertTrue(baseline_experiment_exists)
        self.assertEqual(latest["experiment_id"], "exp_unit")
        self.assertEqual(latest["candidate_ids"], ["memory.copy_cast_cleanup"])
        self.assertEqual(latest["experiment_dir"], "experiments/exp_unit_memory_copy_cast_cleanup")
        self.assertEqual(latest["experiment_dir_abs"], str(exp_paths.experiment_dir))
        self.assertEqual(latest["result_json"], "experiments/exp_unit_memory_copy_cast_cleanup/result.json")
        self.assertEqual(latest["result_json_abs"], str(exp_paths.result_json))
        self.assertEqual(latest["state_after_json"], "experiments/exp_unit_memory_copy_cast_cleanup/state_after.json")
        self.assertEqual(latest["state_after_json_abs"], str(exp_paths.state_after_json))
        self.assertNotIn("result", latest)
        self.assertIn("## memory.copy_cast_cleanup - copy_cast", patch_points)
        self.assertIn("- Status: planned", patch_points)
        for field in (
            "Evidence source",
            "Hotspot",
            "Suggested patch location",
            "Forbidden locations",
            "Root cause attribution",
            "Patch idea",
            "Expected gain",
            "Risk",
            "Verification command",
            "Related artifacts",
            "Final conclusion",
        ):
            self.assertIn(f"- {field}:", patch_points)

    def test_json_experiment_recorder_distinguishes_variant_and_combination_experiments(self):
        scenario = Scenario(model_name="unit")
        state = OptimizationState(state_id="state", model_id="unit")
        memory = get_candidate("memory.copy_cast_cleanup")
        attention = get_candidate("attention.mask_cache")
        variants = (
            Variant("copy_cast:memory.copy_cast_cleanup", "copy_cast", memory, score=0.4, expected_gain=0.2, rank=0),
            Variant("attention:attention.mask_cache", "attention", attention, score=0.3, expected_gain=0.15, rank=0),
        )
        beam_state = BeamState(
            id="beam_unit",
            variants=variants,
            score=0.7,
            expected_gain=0.32,
        )
        combination = CombinationPlan(
            id="combo_unit",
            beam_state=beam_state,
            rank=0,
            reason="unit combination",
            truncated=True,
        )
        plan = Plan(
            id="plan_combo",
            candidates=(memory, attention),
            reason="unit combination",
            expected_gain=0.32,
            expected_risk=0.15,
            expected_cost=0.4,
            variants=variants,
            beam_state=beam_state,
            combination=combination,
            experiment_kind="combination",
        )
        experiment = Experiment(
            id="exp_combo",
            parent_state_id="root",
            plan=plan,
            scenario=scenario,
        )
        experiment.result = Result(
            experiment_id="exp_combo",
            candidate_ids=("memory.copy_cast_cleanup", "attention.mask_cache"),
            correctness_pass=True,
            correctness_metrics={},
            before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", 8.0, "ms", Direction.LOWER_IS_BETTER)},
            verdict=Verdict.KEEP,
            verdict_reason="improved",
            artifacts={
                "experiment_kind": "combination",
                "variants": [variant.to_dict() for variant in variants],
                "variant_ids": [variant.id for variant in variants],
                "beam_state": beam_state.to_dict(),
                "combination": combination.to_dict(),
            },
        )
        state.register_experiment(experiment)

        with tempfile.TemporaryDirectory() as tmp:
            session_paths = SessionPaths(
                root=Path(tmp) / "model_level_runs",
                model_slug="unit",
                scenario_slug="bs1_fp16_npu",
                session_id="session_001",
            )
            JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)(experiment, state)
            exp_paths = session_paths.experiment(
                "exp_combo",
                "memory.copy_cast_cleanup",
                directory_name="exp_combo_memory_copy_cast_cleanup",
            )
            latest = json.loads(session_paths.latest_experiment_json.read_text())
            correctness = json.loads(exp_paths.correctness_json.read_text())
            measure = json.loads(exp_paths.measure_json.read_text())
            timeline = json.loads(session_paths.timeline_json.read_text())
            patch_points = session_paths.patch_points_md.read_text()

        self.assertEqual(latest["experiment_kind"], "combination")
        self.assertEqual(set(latest["variant_ids"]), {"copy_cast:memory.copy_cast_cleanup", "attention:attention.mask_cache"})
        self.assertEqual(correctness["experiment_kind"], "combination")
        self.assertEqual(measure["experiment_kind"], "combination")
        self.assertEqual(timeline["experiments"][0]["experiment_kind"], "combination")
        self.assertIn("- Experiment kind: combination", patch_points)
        self.assertIn("copy_cast:memory.copy_cast_cleanup", patch_points)
        self.assertIn("attention:attention.mask_cache", patch_points)

    def test_build_pipeline_default_recorder_can_use_session_paths(self):
        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        candidate = get_candidate("memory.copy_cast_cleanup")
        analyses = iter([
            AnalysisReport(
                profile_id="before",
                scenario=scenario,
                metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
                hotspots=(Hotspot("copy_cast", 0.5),),
                bottlenecks=(Bottleneck("copy_cast", Phase.E2E, 0.5, 0.95, ("session layout",), ("copy_cast_cleanup",)),),
                facts=frozenset({"device:npu", "memory:copy_cast_seen"}),
            ),
            AnalysisReport(
                profile_id="after",
                scenario=scenario,
                metrics={"tpot_ms": Metric("tpot_ms", 8.0, "ms", Direction.LOWER_IS_BETTER)},
                hotspots=(Hotspot("copy_cast", 0.2),),
                bottlenecks=(Bottleneck("copy_cast", Phase.E2E, 0.2, 0.80, ("session layout after",), ("copy_cast_cleanup",)),),
                facts=frozenset({"device:npu", "memory:copy_cast_seen"}),
            ),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "model.py"
            target.write_text("x = tensor.to('npu')\n")
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "memory.copy_cast_cleanup.patch"
            patch.write_text(
                """diff --git a/model.py b/model.py
--- a/model.py
+++ b/model.py
@@ -1 +1 @@
-x = tensor.to('npu')
+x = tensor
"""
            )
            session_paths = SessionPaths(
                root=Path(tmp) / "model_level_runs",
                model_slug="unit",
                scenario_slug="bs1_in2048_out1_fp16_npu",
                session_id="session_001",
            )
            dispatcher = ActionDispatcher()
            context = ActionContext(
                repo_dir=repo,
                workspace=session_paths.session_dir,
                metadata={"patches": {"memory.copy_cast_cleanup": str(patch)}},
            )
            pipeline = build_optimization_pipeline(
                run_dir=repo,
                scenario=scenario,
                objective=objective,
                workspace=session_paths.session_dir,
                session_paths=session_paths,
                profile_fn=lambda: self.fail("profile_fn should not be used when controlled analysis_fn is installed"),
                analysis_fn=lambda: next(analyses),
                after_analysis_fn=lambda: next(analyses),
                apply_fn=build_dispatch_apply_fn(dispatcher, context, dry_run=False),
                revert_fn=build_dispatch_revert_fn(dispatcher, context),
                verify_fn=lambda: (True, {}),
                registry=[candidate],
                state=state,
            )
            final_state = pipeline.run()
            latest = json.loads(session_paths.latest_experiment_json.read_text())
            exp_paths = session_paths.experiment(
                latest["experiment_id"],
                latest["candidate_ids"][0],
                directory_name=Path(latest["experiment_dir"]).name,
            )
            result = json.loads(exp_paths.result_json.read_text())
            state_after = json.loads(exp_paths.state_after_json.read_text())
            baseline_experiment_exists = (session_paths.baseline_dir / "experiment.json").exists()

        self.assertIn("memory.copy_cast_cleanup", final_state.applied_candidates)
        self.assertEqual(result["verdict"], "keep")
        self.assertEqual(state_after["applied_candidates"], ["memory.copy_cast_cleanup"])
        self.assertEqual(latest["result_json"], f"{latest['experiment_dir']}/result.json")
        self.assertEqual(latest["result_json_abs"], str(exp_paths.result_json))
        self.assertTrue(baseline_experiment_exists)

    def test_build_pipeline_default_json_recorder_runs_controlled_before_after_smoke(self):
        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        candidate = get_candidate("memory.copy_cast_cleanup")
        analyses = iter([
            AnalysisReport(
                profile_id="before",
                scenario=scenario,
                metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
                hotspots=(Hotspot("copy_cast", 0.5),),
                bottlenecks=(Bottleneck("copy_cast", Phase.E2E, 0.5, 0.95, ("controlled smoke",), ("copy_cast_cleanup",)),),
                facts=frozenset({"device:npu", "memory:copy_cast_seen"}),
            ),
            AnalysisReport(
                profile_id="after",
                scenario=scenario,
                metrics={"tpot_ms": Metric("tpot_ms", 8.5, "ms", Direction.LOWER_IS_BETTER)},
                hotspots=(Hotspot("copy_cast", 0.2),),
                bottlenecks=(Bottleneck("copy_cast", Phase.E2E, 0.2, 0.80, ("controlled smoke after",), ("copy_cast_cleanup",)),),
                facts=frozenset({"device:npu", "memory:copy_cast_seen"}),
            ),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "model.py"
            target.write_text("x = tensor.to('npu')\n")
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "memory.copy_cast_cleanup.patch"
            patch.write_text(
                """diff --git a/model.py b/model.py
--- a/model.py
+++ b/model.py
@@ -1 +1 @@
-x = tensor.to('npu')
+x = tensor
"""
            )
            workspace = Path(tmp) / "workspace"
            dispatcher = ActionDispatcher()
            context = ActionContext(
                repo_dir=repo,
                workspace=workspace,
                metadata={"patches": {"memory.copy_cast_cleanup": str(patch)}},
            )
            pipeline = build_optimization_pipeline(
                run_dir=repo,
                scenario=scenario,
                objective=objective,
                workspace=workspace,
                profile_fn=lambda: self.fail("profile_fn should not be used when controlled analysis_fn is installed"),
                analysis_fn=lambda: next(analyses),
                after_analysis_fn=lambda: next(analyses),
                apply_fn=build_dispatch_apply_fn(dispatcher, context, dry_run=False),
                revert_fn=build_dispatch_revert_fn(dispatcher, context),
                verify_fn=lambda: (True, {}),
                registry=[candidate],
                state=state,
            )
            final_state = pipeline.run()

            self.assertEqual(target.read_text(), "x = tensor\n")
            latest = json.loads((workspace / "latest_experiment.json").read_text())
            result_path = workspace / "experiments" / latest["experiment_id"] / "result.json"
            result = json.loads(result_path.read_text())
            state_json = json.loads((workspace / "experiments" / latest["experiment_id"] / "state.json").read_text())

        self.assertIn("memory.copy_cast_cleanup", final_state.applied_candidates)
        handle = result["artifacts"]["plan_handle"]["handles"][0]
        self.assertEqual(handle["action_id"], "memory.copy_cast_cleanup")
        self.assertEqual(handle["status"], "applied")
        self.assertEqual(handle["final_status"], "kept")
        self.assertEqual(handle["artifacts"]["modified_files"], "model.py")
        self.assertEqual(result["verdict"], "keep")
        self.assertIn("improved", result["verdict_reason"])
        self.assertEqual(state_json["applied_candidates"], ["memory.copy_cast_cleanup"])

    def test_run_artifact_before_after_smoke_records_copy_cast_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            before_run_dir = Path(tmp) / "before_run"
            after_run_dir = Path(tmp) / "after_run"
            before_name, _ = self._write_run_artifact_fixture(before_run_dir)
            _, after_name = self._write_run_artifact_fixture(after_run_dir)
            self._switch_best_experiment(before_run_dir, before_name)
            self._switch_best_experiment(after_run_dir, after_name)
            self._set_after_latency(after_run_dir, 8.0)

            before_analysis = analyze_model(before_run_dir, scenario=Scenario(model_name="unit-model"))
            self.assertIn("bottleneck:copy_cast", before_analysis.facts)
            self.assertIn("device:npu", before_analysis.facts)

            model_file = before_run_dir / "runner" / "model_files" / "__init__.py"
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "memory.copy_cast_cleanup.patch"
            patch.write_text(
                """diff --git a/runner/model_files/__init__.py b/runner/model_files/__init__.py
--- a/runner/model_files/__init__.py
+++ b/runner/model_files/__init__.py
@@ -1,2 +1,2 @@
-# Unit model optimization patch variants.
+# Unit model optimization patch variants (smoke-applied).
 ENABLED = False
"""
            )
            workspace = Path(tmp) / "workspace"
            dispatcher = ActionDispatcher()
            context = ActionContext(
                repo_dir=before_run_dir,
                workspace=workspace,
                metadata={"patches": {"memory.copy_cast_cleanup": str(patch)}},
            )
            measured = []

            def measure_fn():
                measured.append(str(after_run_dir))

            def verify_fn():
                return True, {"cosine": Metric("cosine", 1.0, "", Direction.HIGHER_IS_BETTER)}

            final_state = run_experiment(
                run_dir=before_run_dir,
                after_run_dir=after_run_dir,
                scenario=Scenario(model_name="unit-model"),
                objective=Objective(primary_metric="latency_s", min_gain=0.01, max_rounds=1),
                workspace=workspace,
                profile_fn=lambda: self.fail("profile_fn should not be used when analysis_fn is wired"),
                apply_fn=build_dispatch_apply_fn(dispatcher, context, dry_run=False),
                revert_fn=build_dispatch_revert_fn(dispatcher, context),
                verify_fn=verify_fn,
                measure_fn=measure_fn,
                registry=[get_candidate("memory.copy_cast_cleanup")],
            )

            latest = json.loads((workspace / "latest_experiment.json").read_text())
            exp_dir = workspace / "experiments" / latest["experiment_id"]
            result = json.loads((exp_dir / "result.json").read_text())
            state_json = json.loads((exp_dir / "state.json").read_text())

            self.assertIn("smoke-applied", model_file.read_text())

        self.assertIn("memory.copy_cast_cleanup", final_state.applied_candidates)
        self.assertEqual(result["verdict"], "keep")
        self.assertIn("improved", result["verdict_reason"])
        self.assertEqual(result["before_metrics"]["latency_s"]["value"], 10.0)
        self.assertEqual(result["after_metrics"]["latency_s"]["value"], 8.0)
        self.assertEqual(measured, [str(after_run_dir)])
        self.assertEqual(result["artifacts"]["before_analysis_source"]["run_dir"], str(before_run_dir))
        self.assertEqual(result["artifacts"]["after_analysis_source"]["run_dir"], str(after_run_dir))
        self.assertEqual(result["artifacts"]["plan_handle"]["handles"][0]["action_id"], "memory.copy_cast_cleanup")
        self.assertEqual(result["artifacts"]["plan_handle"]["handles"][0]["artifacts"]["modified_files"], "runner/model_files/__init__.py")
        self.assertNotIn("device:npu", state_json["facts"])

    def test_vertical_slice_runner_runs_artifact_backed_copy_cast_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before_run_dir = root / "before_run"
            after_source_dir = root / "after_source"
            after_run_dir = root / "after_run"
            before_name, _ = self._write_run_artifact_fixture(before_run_dir)
            _, after_name = self._write_run_artifact_fixture(after_source_dir)
            self._switch_best_experiment(before_run_dir, before_name)
            self._switch_best_experiment(after_source_dir, after_name)
            self._set_after_latency(after_source_dir, 8.0)

            patch_repo = root / "patch_repo"
            shutil.copytree(before_run_dir / "runner", patch_repo / "runner")
            model_file = patch_repo / "runner" / "model_files" / "__init__.py"
            patch = root / "memory.copy_cast_cleanup.patch"
            patch.write_text(
                """diff --git a/runner/model_files/__init__.py b/runner/model_files/__init__.py
--- a/runner/model_files/__init__.py
+++ b/runner/model_files/__init__.py
@@ -1,2 +1,2 @@
-# Unit model optimization patch variants.
+# Unit model optimization patch variants (vertical-smoke).
 ENABLED = False
"""
            )

            session_paths = SessionPaths(
                root=root / "workspace" / "model_level_runs",
                model_slug="unit_model",
                scenario_slug="bs1_in2048_out1_fp16_npu",
                session_id="session_vertical",
            )

            run = run_vertical_slice(
                before_run_dir=before_run_dir,
                after_artifact_source=after_source_dir,
                after_run_dir=after_run_dir,
                patch_repo=patch_repo,
                workspace=root / "workspace",
                session_paths=session_paths,
                scenario=Scenario(model_name="unit-model"),
                objective=Objective(primary_metric="latency_s", min_gain=0.01, max_rounds=1),
                patch_file=patch,
            )

            latest = run.latest_experiment
            experiment_dir = session_paths.session_dir / latest["experiment_dir"]
            patch_manifest = json.loads(
                (experiment_dir / "apply" / "actions" / "memory_copy_cast_cleanup" / "patch_manifest.json").read_text()
            )
            patch_points = session_paths.patch_points_md.read_text()
            correctness = json.loads((experiment_dir / "verify" / "correctness.json").read_text())
            measure = json.loads((experiment_dir / "measure" / "measure.json").read_text())
            before_source = json.loads((experiment_dir / "before" / "analysis_source.json").read_text())
            after_source = json.loads((experiment_dir / "after" / "analysis_source.json").read_text())
            experiment = json.loads((experiment_dir / "experiment.json").read_text())
            patched_model_text = model_file.read_text()
            after_result_exists = (after_run_dir / "optimization_result.json").exists()

        self.assertIn("vertical-smoke", patched_model_text)
        self.assertTrue(after_result_exists)
        self.assertIn("memory.copy_cast_cleanup", run.state.applied_candidates)
        self.assertEqual(run.result["verdict"], "keep")
        self.assertEqual(run.result["before_metrics"]["latency_s"]["value"], 10.0)
        self.assertEqual(run.result["after_metrics"]["latency_s"]["value"], 8.0)
        self.assertEqual(run.result["artifacts"]["before_analysis_source"]["run_dir"], str(before_run_dir))
        self.assertEqual(run.result["artifacts"]["after_analysis_source"]["run_dir"], str(after_run_dir))
        self.assertIn("choose memory.copy_cast_cleanup", experiment["plan"]["reason"])
        self.assertEqual(patch_manifest["action_id"], "memory.copy_cast_cleanup")
        self.assertEqual(patch_manifest["recorded_patch"], "apply/actions/memory_copy_cast_cleanup/patch.patch")
        self.assertEqual(patch_manifest["final_status"], "kept")
        self.assertEqual(patch_manifest["modified_files"], ["runner/model_files/__init__.py"])
        self.assertIn("## memory.copy_cast_cleanup - copy_cast", patch_points)
        self.assertIn("- Status: kept", patch_points)
        self.assertIn("runner/model_files/__init__.py", patch_points)
        self.assertIn("python verify.py", patch_points)
        self.assertTrue(correctness["correctness_pass"])
        self.assertEqual(measure["measure_status"], "succeeded")
        self.assertEqual(before_source["run_dir"], str(before_run_dir))
        self.assertEqual(after_source["run_dir"], str(after_run_dir))
        self.assertEqual(run.timeline["experiments"][0]["candidate_ids"], ["memory.copy_cast_cleanup"])
        self.assertEqual(run.timeline["experiments"][0]["action_ids"], ["memory.copy_cast_cleanup"])
        self.assertEqual(run.timeline["experiments"][0]["primary_metric"], "latency_s")
        self.assertEqual(latest["result_json"], f"{latest['experiment_dir']}/result.json")

    def test_real_session_reuses_existing_hf_model_dir_and_writes_profile_run_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "model.safetensors").write_text("weights", encoding="utf-8")
            (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            profile = root / "profile_report.json"
            profile.write_text(
                json.dumps({
                    "model": "unit",
                    "total_device_time_ms": 120.0,
                    "top_kernels": [
                        {"name": "aten::_to_copy", "device_time_ms": 70.0},
                        {"name": "scaled_dot_product_attention", "device_time_ms": 50.0},
                    ],
                }),
                encoding="utf-8",
            )
            run_dir = root / "run"
            latency = write_run_artifacts_from_profile(
                run_dir,
                profile,
                scenario=Scenario(model_name="unit"),
                model_id="unit/model",
                experiment_name="before_profile",
            )
            artifacts = read_model_run_artifacts(run_dir)
            model_dir_ok = looks_like_hf_model_dir(model_dir)
            transformers_dir_ok = looks_like_transformers_model_dir(model_dir)

        self.assertTrue(model_dir_ok)
        self.assertEqual(latency, 0.12)
        self.assertEqual(artifacts.model_id, "unit/model")
        self.assertEqual(artifacts.metrics.current_best_latency_s, 0.12)
        self.assertEqual({op.name for op in artifacts.trace_ops}, {"aten::_to_copy", "scaled_dot_product_attention"})
        self.assertTrue(transformers_dir_ok)

    def test_modelscope_download_command_is_used_when_model_dir_missing(self):
        calls = []

        def fake_run(command, check=False, text=False, capture_output=False):
            calls.append(command)
            model_dir = Path(command[-1])
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "model.safetensors").write_text("weights", encoding="utf-8")
            (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        with tempfile.TemporaryDirectory() as tmp:
            original = subprocess.run
            try:
                subprocess.run = fake_run
                result = ensure_modelscope_model("Qwen/Qwen3-0.6B", Path(tmp) / "model", runner=("modelscope", "download"))
            finally:
                subprocess.run = original

        self.assertEqual(result.status, "downloaded")
        self.assertEqual(result.source, "modelscope")
        self.assertEqual(calls[0][:4], ("modelscope", "download", "--model", "Qwen/Qwen3-0.6B"))

    def test_modelscope_download_retries_yi_alias_and_records_attempts(self):
        calls = []

        def fake_run(command, check=False, text=False, capture_output=False):
            calls.append(command)
            model_dir = Path(command[-1])
            if command[3] == "01ai/Yi-6B":
                model_dir.mkdir(parents=True, exist_ok=True)
                (model_dir / "config.json").write_text("{}", encoding="utf-8")
                (model_dir / "model.safetensors").write_text("weights", encoding="utf-8")
                (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
                return type("Completed", (), {"returncode": 0, "stdout": "ok", "stderr": ""})()
            return type("Completed", (), {"returncode": 1, "stdout": "", "stderr": "not found"})()

        with tempfile.TemporaryDirectory() as tmp:
            original = subprocess.run
            try:
                subprocess.run = fake_run
                result = ensure_modelscope_model("01-ai/Yi-6B", Path(tmp) / "yi", runner=("modelscope", "download"))
            finally:
                subprocess.run = original

        self.assertEqual(result.model_id, "01ai/Yi-6B")
        self.assertEqual(result.status, "downloaded")
        self.assertEqual([call[3] for call in calls], ["01-ai/Yi-6B", "01ai/Yi-6B"])
        self.assertEqual(len(result.attempts), 2)
        self.assertEqual(result.command[:4], ("modelscope", "download", "--model", "01ai/Yi-6B"))

    def test_real_session_cli_builds_yi_defaults_for_true_execution(self):
        args = _parse_real_session_args([
            "--repo-dir", "/tmp/repo",
            "--workspace", "/tmp/workspace",
            "--candidate", "memory.copy_cast_cleanup",
            "--input-len", "128",
            "--max-samples", "4",
            "--verify-mode", "source_patch",
        ])
        config = build_real_session_config_from_args(args)

        self.assertEqual(config.model_id, DEFAULT_MODELSCOPE_MODEL_ID)
        self.assertEqual(config.model_source, "modelscope")
        self.assertEqual(config.model_dir, DEFAULT_YI_MODEL_DIR)
        self.assertEqual(config.module, "transformers")
        self.assertEqual(config.class_name, "AutoModelForCausalLM")
        self.assertEqual(config.dtype, "float16")
        self.assertEqual(config.device, "npu")
        self.assertEqual(config.input_shape, (1, 128))
        self.assertEqual(config.max_samples, 4)
        self.assertEqual(config.max_input_tokens, 128)
        self.assertEqual(config.warmup_iters, 2)
        self.assertEqual(config.profile_iters, 3)
        self.assertEqual(config.max_rounds, 1)
        self.assertEqual(config.min_gain, 0.01)
        self.assertEqual(config.candidate_ids, ("memory.copy_cast_cleanup",))
        self.assertEqual(config.extra_metadata["verify_mode"], "source_patch")

    def test_real_session_model_dir_inspection_reports_missing_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            inspection = inspect_transformers_model_dir(model_dir)

        self.assertTrue(inspection.exists)
        self.assertTrue(inspection.has_config)
        self.assertFalse(inspection.usable_for_transformers)
        self.assertIn("model weights", inspection.missing_reason())

    def test_real_session_model_dir_inspection_requires_sharded_weight_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            (model_dir / "pytorch_model.bin.index.json").write_text(
                json.dumps({
                    "metadata": {"total_size": 4},
                    "weight_map": {
                        "layer.0.weight": "pytorch_model-00001-of-00002.bin",
                        "layer.1.weight": "pytorch_model-00002-of-00002.bin",
                    },
                }),
                encoding="utf-8",
            )

            missing = inspect_transformers_model_dir(model_dir)
            (model_dir / "pytorch_model-00001-of-00002.bin").write_bytes(b"w1")
            (model_dir / "pytorch_model-00002-of-00002.bin").write_bytes(b"w2")
            complete = inspect_transformers_model_dir(model_dir)

        self.assertFalse(missing.usable_for_transformers)
        self.assertEqual(
            missing.missing_weight_files,
            ("pytorch_model-00001-of-00002.bin", "pytorch_model-00002-of-00002.bin"),
        )
        self.assertIn("model weight shards", missing.missing_reason())
        self.assertTrue(complete.usable_for_transformers)
        self.assertEqual(
            complete.weight_files,
            (
                "pytorch_model.bin.index.json",
                "pytorch_model-00001-of-00002.bin",
                "pytorch_model-00002-of-00002.bin",
            ),
        )

    def test_real_session_local_source_fails_fast_for_incomplete_model_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "Missing: model weights"):
                run_real_session(
                    RealSessionConfig(
                        repo_dir=repo,
                        workspace=root / "workspace",
                        model_dir=model_dir,
                        model_source="local",
                        download_model=False,
                        candidate_ids=("memory.copy_cast_cleanup",),
                    ),
                    profile_fn=lambda config: None,
                    verify_fn=lambda: (True, {}),
                )

    def test_real_session_dataset_requires_tokenizer_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "model.safetensors").write_text("weights", encoding="utf-8")
            dataset = root / "prompts.jsonl"
            dataset.write_text('{"prompt": "hello"}\n', encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "requires tokenizer files"):
                run_real_session(
                    RealSessionConfig(
                        repo_dir=repo,
                        workspace=root / "workspace",
                        model_dir=model_dir,
                        dataset_path=dataset,
                        candidate_ids=("memory.copy_cast_cleanup",),
                    ),
                    profile_fn=lambda config: None,
                    verify_fn=lambda: (True, {}),
                )

    def test_real_session_rejects_unimplemented_candidate_apply_scope(self):
        with self.assertRaises(ValueError):
            real_session_candidates(("operator.fused_rope",))

    def test_real_session_accepts_low_ratio_swiglu_group_evidence(self):
        from model_level_pipeline.executors.real_session_runner import _candidate_has_analysis_evidence

        scenario = Scenario(model_name="unit")
        analysis = AnalysisReport(
            profile_id="unit",
            scenario=scenario,
            metrics={},
            hot_groups=(
                OpGroupStat(
                    group="swiglu",
                    phase=Phase.E2E,
                    time_ms=2.0,
                    ratio=0.02,
                    count=32,
                    avg_us=62.5,
                    ops=(),
                ),
            ),
            hotspots=(),
        )
        self.assertTrue(_candidate_has_analysis_evidence(get_candidate("operator.fused_swiglu"), analysis))

    def test_real_session_runs_fake_profile_verify_patch_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            model_file = repo / "model.py"
            model_file.write_text("x = tensor.to('npu')\n", encoding="utf-8")
            model_dir = root / "hf_model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "model.safetensors").write_text("weights", encoding="utf-8")
            (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            (root / "prompts.jsonl").write_text('{"prompt": "hello"}\n', encoding="utf-8")

            session_paths = SessionPaths(
                root=root / "workspace" / "model_level_runs",
                model_slug="qwen_qwen2_5_0_5b_instruct",
                scenario_slug="bs1_in2048_out1_float16_npu_tp1_pp1",
                session_id="session_real",
            )
            session_paths.write_session_files()
            patch = session_paths.available_patches_dir / "memory.copy_cast_cleanup.patch"
            patch.write_text(
                """diff --git a/model.py b/model.py
--- a/model.py
+++ b/model.py
@@ -1 +1 @@
-x = tensor.to('npu')
+x = tensor
""",
                encoding="utf-8",
            )

            profile_calls = []

            def fake_profile(config):
                profile_calls.append(str(config.output))
                self.assertEqual(config.dataset_path, root / "prompts.jsonl")
                total_ms = 100.0 if len(profile_calls) == 1 else 80.0
                copy_ms = 60.0 if len(profile_calls) == 1 else 20.0
                config.output.parent.mkdir(parents=True, exist_ok=True)
                config.output.write_text(
                    json.dumps({
                        "schema_version": 2,
                        "model": "Qwen/Qwen2.5-0.5B-Instruct",
                        "pretrained": str(model_dir),
                        "input_shape": [1, 2048],
                        "dtype": "float16",
                        "device_kind": "npu",
                        "total_device_time_ms": total_ms,
                        "top_kernels": [
                            {"name": "aten::_to_copy", "device_time_ms": copy_ms, "device_time_us": copy_ms * 1000.0},
                            {"name": "scaled_dot_product_attention", "device_time_ms": 40.0, "device_time_us": 40000.0},
                        ],
                    }),
                    encoding="utf-8",
                )

            run = run_real_session(
                RealSessionConfig(
                    repo_dir=repo,
                    workspace=root / "workspace",
                    model_dir=model_dir,
                    dataset_path=root / "prompts.jsonl",
                    patch_repo=repo,
                    candidate_ids=("memory.copy_cast_cleanup",),
                    max_rounds=1,
                    session_id="session_real",
                ),
                download_fn=lambda model_id, target: ModelDownloadResult(model_id, model_dir, "reused"),
                profile_fn=fake_profile,
                verify_fn=lambda: (True, {}),
                session_paths=session_paths,
            )

            latest = run.latest_experiment
            experiment_dir = session_paths.session_dir / latest["experiment_dir"]
            patch_manifest = json.loads(
                (experiment_dir / "apply" / "actions" / "memory_copy_cast_cleanup" / "patch_manifest.json").read_text()
            )
            patch_points = session_paths.patch_points_md.read_text()
            patched_model = model_file.read_text(encoding="utf-8")
            experience = (repo / "model_level_pipeline" / "patch_experience" / "memory" / "copy_cast_cleanup.md").read_text()
            yi_notes = (repo / "model_level_pipeline" / "patch_experience" / "session_notes" / "yi_6b.md").read_text()

        self.assertEqual(len(profile_calls), 2)
        self.assertEqual(patched_model, "x = tensor\n")
        self.assertEqual(run.model.status, "reused")
        self.assertEqual(run.result["verdict"], "keep")
        self.assertIn("memory.copy_cast_cleanup", run.state.applied_candidates)
        self.assertEqual(run.result["before_metrics"]["latency_s"]["value"], 0.1)
        self.assertEqual(run.result["after_metrics"]["latency_s"]["value"], 0.08)
        self.assertEqual(run.result["artifacts"]["experiment_kind"], "variant")
        self.assertIn("variant_ids", run.result["artifacts"])
        self.assertEqual(patch_manifest["final_status"], "kept")
        self.assertIn("memory.copy_cast_cleanup", patch_points)
        self.assertEqual(run.timeline["experiments"][0]["candidate_ids"], ["memory.copy_cast_cleanup"])
        self.assertIn("Verdict: keep", experience)
        self.assertIn("Modified files: model.py", experience)
        self.assertIn("memory.copy_cast_cleanup", yi_notes)

    def test_real_session_records_source_patch_verify_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            model_file = repo / "model.py"
            model_file.write_text("x = tensor.to('npu')\n", encoding="utf-8")
            model_dir = root / "hf_model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "model.safetensors").write_text("weights", encoding="utf-8")
            (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

            session_paths = SessionPaths(
                root=root / "workspace" / "model_level_runs",
                model_slug="yi",
                scenario_slug="bs1_in128_out1_float16_npu_tp1_pp1",
                session_id="session_source_verify",
            )
            session_paths.write_session_files()
            patch = session_paths.available_patches_dir / "memory.copy_cast_cleanup.patch"
            patch.write_text(
                """diff --git a/model.py b/model.py
--- a/model.py
+++ b/model.py
@@ -1 +1 @@
-x = tensor.to('npu')
+x = tensor
""",
                encoding="utf-8",
            )

            def fake_profile(config):
                total_ms = 100.0 if not config.output.name.startswith("after") else 80.0
                config.output.parent.mkdir(parents=True, exist_ok=True)
                config.output.write_text(
                    json.dumps({
                        "schema_version": 2,
                        "total_device_time_ms": total_ms,
                        "top_kernels": [{"name": "aten::_to_copy", "device_time_ms": 40.0, "device_time_us": 40000.0}],
                    }),
                    encoding="utf-8",
                )

            run = run_real_session(
                RealSessionConfig(
                    repo_dir=repo,
                    workspace=root / "workspace",
                    model_id="01-ai/Yi-6B",
                    model_dir=model_dir,
                    patch_repo=repo,
                    candidate_ids=("memory.copy_cast_cleanup",),
                    input_shape=(1, 128),
                    max_rounds=1,
                    session_id="session_source_verify",
                    extra_metadata={"verify_mode": "source_patch", "profile_mode": "subprocess"},
                ),
                download_fn=lambda model_id, target: ModelDownloadResult(model_id, model_dir, "reused"),
                profile_fn=fake_profile,
                verify_fn=lambda: (True, {}),
                session_paths=session_paths,
            )

            latest = run.latest_experiment
            result = json.loads((session_paths.session_dir / latest["result_json"]).read_text())
            patch_points = session_paths.patch_points_md.read_text()

        command = result["artifacts"]["verification_command"]
        self.assertIn("model_level_pipeline.tools.source_patch_verify", command)
        self.assertIn("AUTOKERNEL_DISABLE_NPU_RMSNORM_PATCH=1", command)
        self.assertIn("model_level_pipeline.tools.source_patch_verify", patch_points)

    def test_real_session_missing_explicit_patch_records_revert_failure_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            (repo / "model.py").write_text("x = tensor.to('npu')\n", encoding="utf-8")
            model_dir = root / "hf_model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "model.safetensors").write_text("weights", encoding="utf-8")
            (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

            def fake_profile(config):
                config.output.parent.mkdir(parents=True, exist_ok=True)
                config.output.write_text(
                    json.dumps({
                        "schema_version": 2,
                        "total_device_time_ms": 100.0,
                        "top_kernels": [{"name": "aten::_to_copy", "device_time_ms": 60.0, "device_time_us": 60000.0}],
                    }),
                    encoding="utf-8",
                )

            run = run_real_session(
                RealSessionConfig(
                    repo_dir=repo,
                    workspace=root / "workspace",
                    model_dir=model_dir,
                    patch_repo=repo,
                    candidate_ids=("memory.copy_cast_cleanup",),
                    max_rounds=1,
                    session_id="session_missing_patch",
                ),
                download_fn=lambda model_id, target: ModelDownloadResult(model_id, model_dir, "reused"),
                profile_fn=fake_profile,
                verify_fn=lambda: (True, {}),
            )

        self.assertEqual(run.result["verdict"], "revert")
        self.assertEqual(run.result["failure_stage"], "apply")
        self.assertIn("memory.copy_cast_cleanup", run.state.reverted_candidates)
        self.assertFalse(run.state.applied_candidates)

    def test_real_session_no_copy_cast_evidence_moves_on_without_patch_apply(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            (repo / "model.py").write_text("x = tensor.to('npu')\n", encoding="utf-8")
            model_dir = root / "hf_model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "model.safetensors").write_text("weights", encoding="utf-8")
            (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

            def fake_profile(config):
                config.output.parent.mkdir(parents=True, exist_ok=True)
                config.output.write_text(
                    json.dumps({
                        "schema_version": 2,
                        "total_device_time_ms": 100.0,
                        "top_kernels": [{"name": "scaled_dot_product_attention", "device_time_ms": 100.0, "device_time_us": 100000.0}],
                    }),
                    encoding="utf-8",
                )

            run = run_real_session(
                RealSessionConfig(
                    repo_dir=repo,
                    workspace=root / "workspace",
                    model_id="01-ai/Yi-6B",
                    model_dir=model_dir,
                    patch_repo=repo,
                    candidate_ids=("memory.copy_cast_cleanup",),
                    max_rounds=1,
                    session_id="session_no_copy",
                ),
                download_fn=lambda model_id, target: ModelDownloadResult(model_id, model_dir, "reused"),
                profile_fn=fake_profile,
                verify_fn=lambda: self.fail("verify_fn should not run without matching copy/cast evidence"),
            )

            patch_points = run.session_paths.patch_points_md.read_text()
            experience = (repo / "model_level_pipeline" / "patch_experience" / "memory" / "copy_cast_cleanup.md").read_text()

        self.assertEqual(run.result["verdict"], "move_on")
        self.assertEqual(run.result["after_metrics_source"], "before_metrics_no_matching_candidate_evidence")
        self.assertIn("memory.copy_cast_cleanup", run.state.moved_on_candidates)
        self.assertIn("no matching baseline profile evidence", run.result["verdict_reason"])
        self.assertIn("- Status: reverted", patch_points)
        self.assertIn("Verdict: move_on", experience)

    def test_real_session_cli_blocker_writes_machine_readable_evidence(self):
        import model_level_pipeline.executors.real_session_runner as runner_mod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = RealSessionConfig(
                repo_dir=root / "repo",
                workspace=root / "workspace",
                model_id="01-ai/Yi-6B",
                model_source="modelscope",
                model_dir=Path("workspace/models/yi_6b"),
                candidate_ids=("memory.copy_cast_cleanup",),
                input_shape=(1, 128),
                max_samples=4,
                max_input_tokens=128,
            )
            config.repo_dir.mkdir()
            paths = SessionPaths(
                root=config.workspace / "model_level_runs",
                model_slug="01_ai_Yi_6B",
                scenario_slug="bs1_in128_out1_float16_npu_tp1_pp1",
                session_id="session_blocked",
            )
            runner_mod._record_real_session_blocker(
                config=config,
                paths=paths,
                error=RuntimeError("modelscope missing"),
            )
            blocker = json.loads((paths.reports_dir / "blocker.json").read_text())
            session = json.loads(paths.session_json.read_text())
            notes = (config.repo_dir / "model_level_pipeline" / "patch_experience" / "session_notes" / "yi_6b.md").read_text()

        self.assertEqual(blocker["status"], "blocked")
        self.assertEqual(blocker["model"]["modelscope_attempt_ids"], ["01-ai/Yi-6B", "01ai/Yi-6B"])
        self.assertIn("model_dir_inspection", blocker["model"])
        self.assertIn("modelscope_commands", session["metadata"]["blocker"])
        self.assertIn("model_dir_inspection", session["metadata"]["blocker"])
        self.assertIn("next", session["metadata"]["blocker"])
        self.assertIn("Environment:", notes)
        self.assertIn("Model dir inspection:", notes)

    def test_default_json_recorder_records_move_on_and_reverted_file_state(self):
        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        candidate = get_candidate("memory.copy_cast_cleanup")
        analyses = iter([
            AnalysisReport(
                profile_id="before",
                scenario=scenario,
                metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
                hotspots=(Hotspot("copy_cast", 0.5),),
                bottlenecks=(Bottleneck("copy_cast", Phase.E2E, 0.5, 0.95, ("controlled smoke",), ("copy_cast_cleanup",)),),
                facts=frozenset({"device:npu", "memory:copy_cast_seen"}),
            ),
            AnalysisReport(
                profile_id="after",
                scenario=scenario,
                metrics={"tpot_ms": Metric("tpot_ms", 9.9, "ms", Direction.LOWER_IS_BETTER)},
                hotspots=(Hotspot("copy_cast", 0.5),),
                bottlenecks=(Bottleneck("copy_cast", Phase.E2E, 0.5, 0.80, ("controlled smoke after",), ("copy_cast_cleanup",)),),
                facts=frozenset({"device:npu", "memory:copy_cast_seen"}),
            ),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "model.py"
            target.write_text("x = tensor.to('npu')\n")
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "memory.copy_cast_cleanup.patch"
            patch.write_text(
                """diff --git a/model.py b/model.py
--- a/model.py
+++ b/model.py
@@ -1 +1 @@
-x = tensor.to('npu')
+x = tensor
"""
            )
            workspace = Path(tmp) / "workspace"
            dispatcher = ActionDispatcher()
            context = ActionContext(
                repo_dir=repo,
                workspace=workspace,
                metadata={"patches": {"memory.copy_cast_cleanup": str(patch)}},
            )
            pipeline = build_optimization_pipeline(
                run_dir=repo,
                scenario=scenario,
                objective=objective,
                workspace=workspace,
                profile_fn=lambda: self.fail("profile_fn should not be used when controlled analysis_fn is installed"),
                analysis_fn=lambda: next(analyses),
                after_analysis_fn=lambda: next(analyses),
                apply_fn=build_dispatch_apply_fn(dispatcher, context, dry_run=False),
                revert_fn=build_dispatch_revert_fn(dispatcher, context),
                verify_fn=lambda: (True, {}),
                registry=[candidate],
                state=state,
            )
            final_state = pipeline.run()

            self.assertEqual(target.read_text(), "x = tensor.to('npu')\n")
            latest = json.loads((workspace / "latest_experiment.json").read_text())
            exp_dir = workspace / "experiments" / latest["experiment_id"]
            result = json.loads((exp_dir / "result.json").read_text())
            state_json = json.loads((exp_dir / "state.json").read_text())

        self.assertIn("memory.copy_cast_cleanup", final_state.moved_on_candidates)
        self.assertEqual(result["verdict"], "move_on")
        self.assertIn("below threshold", result["verdict_reason"])
        handle = result["artifacts"]["plan_handle"]["handles"][0]
        self.assertEqual(handle["status"], "applied")
        self.assertEqual(handle["final_status"], "reverted")
        self.assertEqual(handle["artifacts"]["modified_files"], "model.py")
        self.assertEqual(state_json["moved_on_candidates"]["memory.copy_cast_cleanup"], result["verdict_reason"])

    def test_default_json_recorder_records_attention_mask_cache_keep(self):
        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        candidate = get_candidate("attention.mask_cache")
        analyses = iter([
            AnalysisReport(
                profile_id="before",
                scenario=scenario,
                metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
                hotspots=(Hotspot("attention", 0.35),),
                bottlenecks=(Bottleneck("attention", Phase.E2E, 0.35, 0.90, ("controlled attention smoke",), ("mask_cache",)),),
                facts=frozenset({"device:npu", "phase:decode_seen"}),
            ),
            AnalysisReport(
                profile_id="after",
                scenario=scenario,
                metrics={"tpot_ms": Metric("tpot_ms", 8.8, "ms", Direction.LOWER_IS_BETTER)},
                hotspots=(Hotspot("attention", 0.20),),
                bottlenecks=(Bottleneck("attention", Phase.E2E, 0.20, 0.80, ("controlled attention smoke after",), ("mask_cache",)),),
                facts=frozenset({"device:npu", "phase:decode_seen"}),
            ),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "attention.py"
            target.write_text("mask = build_attention_mask(seq_len)\n")
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "attention.mask_cache.patch"
            patch.write_text(
                """diff --git a/attention.py b/attention.py
--- a/attention.py
+++ b/attention.py
@@ -1 +1 @@
-mask = build_attention_mask(seq_len)
+mask = get_cached_attention_mask(seq_len)
"""
            )
            workspace = Path(tmp) / "workspace"
            dispatcher = ActionDispatcher()
            context = ActionContext(
                repo_dir=repo,
                workspace=workspace,
                metadata={"patches": {"attention.mask_cache": str(patch)}},
            )
            pipeline = build_optimization_pipeline(
                run_dir=repo,
                scenario=scenario,
                objective=objective,
                workspace=workspace,
                profile_fn=lambda: self.fail("profile_fn should not be used when controlled analysis_fn is installed"),
                analysis_fn=lambda: next(analyses),
                after_analysis_fn=lambda: next(analyses),
                apply_fn=build_dispatch_apply_fn(dispatcher, context, dry_run=False),
                revert_fn=build_dispatch_revert_fn(dispatcher, context),
                verify_fn=lambda: (True, {}),
                registry=[candidate],
                state=state,
            )
            final_state = pipeline.run()

            self.assertEqual(target.read_text(), "mask = get_cached_attention_mask(seq_len)\n")
            latest = json.loads((workspace / "latest_experiment.json").read_text())
            exp_dir = workspace / "experiments" / latest["experiment_id"]
            result = json.loads((exp_dir / "result.json").read_text())

        self.assertIn("attention.mask_cache", final_state.applied_candidates)
        self.assertEqual(result["verdict"], "keep")
        handle = result["artifacts"]["plan_handle"]["handles"][0]
        self.assertEqual(handle["action_id"], "attention.mask_cache")
        self.assertEqual(handle["status"], "applied")
        self.assertEqual(handle["final_status"], "kept")
        self.assertEqual(handle["artifacts"]["modified_files"], "attention.py")
        self.assertIn("patch_sha256", handle["artifacts"])

    def test_default_json_recorder_records_correctness_revert_without_after_analysis(self):
        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=0.05, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        candidate = get_candidate("memory.copy_cast_cleanup")
        analysis_calls = 0

        def analysis_fn():
            nonlocal analysis_calls
            analysis_calls += 1
            if analysis_calls > 1:
                self.fail("after analysis should not run when correctness fails")
            return AnalysisReport(
                profile_id="before",
                scenario=scenario,
                metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
                hotspots=(Hotspot("copy_cast", 0.5),),
                bottlenecks=(Bottleneck("copy_cast", Phase.E2E, 0.5, 0.95, ("controlled smoke",), ("copy_cast_cleanup",)),),
                facts=frozenset({"device:npu", "memory:copy_cast_seen"}),
            )

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "model.py"
            target.write_text("x = tensor.to('npu')\n")
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "memory.copy_cast_cleanup.patch"
            patch.write_text(
                """diff --git a/model.py b/model.py
--- a/model.py
+++ b/model.py
@@ -1 +1 @@
-x = tensor.to('npu')
+x = tensor
"""
            )
            workspace = Path(tmp) / "workspace"
            dispatcher = ActionDispatcher()
            context = ActionContext(
                repo_dir=repo,
                workspace=workspace,
                metadata={"patches": {"memory.copy_cast_cleanup": str(patch)}},
            )
            pipeline = build_optimization_pipeline(
                run_dir=repo,
                scenario=scenario,
                objective=objective,
                workspace=workspace,
                profile_fn=lambda: self.fail("profile_fn should not be used when controlled analysis_fn is installed"),
                analysis_fn=analysis_fn,
                apply_fn=build_dispatch_apply_fn(dispatcher, context, dry_run=False),
                revert_fn=build_dispatch_revert_fn(dispatcher, context),
                verify_fn=lambda: (False, {"cosine": Metric("cosine", 0.1, "", Direction.HIGHER_IS_BETTER)}),
                registry=[candidate],
                state=state,
            )
            final_state = pipeline.run()

            self.assertEqual(target.read_text(), "x = tensor.to('npu')\n")
            latest = json.loads((workspace / "latest_experiment.json").read_text())
            exp_dir = workspace / "experiments" / latest["experiment_id"]
            result = json.loads((exp_dir / "result.json").read_text())
            state_json = json.loads((exp_dir / "state.json").read_text())

        self.assertEqual(analysis_calls, 1)
        self.assertIn("memory.copy_cast_cleanup", final_state.reverted_candidates)
        self.assertFalse(result["correctness_pass"])
        self.assertEqual(result["error"], "correctness failed")
        self.assertEqual(result["verdict"], "revert")
        self.assertEqual(result["verdict_reason"], "correctness failed")
        handle = result["artifacts"]["plan_handle"]["handles"][0]
        self.assertEqual(handle["status"], "applied")
        self.assertEqual(handle["final_status"], "reverted")
        self.assertEqual(handle["artifacts"]["modified_files"], "model.py")
        self.assertEqual(state_json["reverted_candidates"]["memory.copy_cast_cleanup"], "correctness failed")


class ActionDispatchTests(unittest.TestCase):
    def test_dispatcher_dry_run_returns_planned_handle(self):
        candidate = get_candidate("memory.copy_cast_cleanup")
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            context = ActionContext(repo_dir=Path(tmp), workspace=Path(tmp) / "workspace")
            handle = dispatcher.apply_candidate(candidate, context, dry_run=True)
        self.assertEqual(handle.action_id, "memory.copy_cast_cleanup")
        self.assertEqual(handle.status, "planned")
        self.assertFalse(handle.reversible)
        self.assertIn("dry-run", handle.message)

    def test_attention_mask_cache_dry_run_returns_planned_handle(self):
        candidate = get_candidate("attention.mask_cache")
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            context = ActionContext(repo_dir=Path(tmp), workspace=Path(tmp) / "workspace")
            handle = dispatcher.apply_candidate(candidate, context, dry_run=True)
        self.assertEqual(handle.action_id, "attention.mask_cache")
        self.assertEqual(handle.status, "planned")
        self.assertFalse(handle.reversible)
        self.assertIn("dry-run", handle.message)

    def test_dispatcher_real_apply_requires_implemented_handler_for_planned_actions(self):
        candidate = get_candidate("memory.layout_cleanup")
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            context = ActionContext(repo_dir=Path(tmp), workspace=Path(tmp) / "workspace")
            with self.assertRaises(ActionNotImplementedError):
                dispatcher.apply_candidate(candidate, context, dry_run=False)

    def test_dispatcher_rejects_unregistered_action(self):
        candidate = Candidate(
            "unit.unknown",
            "Unknown",
            "unit",
            "unit",
            Phase.E2E,
            "unit.unknown",
        )
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            context = ActionContext(repo_dir=Path(tmp), workspace=Path(tmp) / "workspace")
            with self.assertRaises(ActionNotRegisteredError):
                dispatcher.apply_candidate(candidate, context, dry_run=True)

    def test_dispatch_apply_and_revert_functions_work_with_pipeline_handles(self):
        candidate = get_candidate("memory.copy_cast_cleanup")
        plan = Plan(
            id="plan_unit",
            candidates=(candidate,),
            reason="unit",
            expected_gain=0.1,
            expected_risk=0.1,
            expected_cost=0.1,
        )
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            context = ActionContext(repo_dir=Path(tmp), workspace=Path(tmp) / "workspace")
            apply_fn = build_dispatch_apply_fn(dispatcher, context, dry_run=True)
            revert_fn = build_dispatch_revert_fn(dispatcher, context)
            plan_handle = apply_fn(plan)
            revert_fn(plan_handle)
        self.assertIsInstance(plan_handle, PlanHandle)
        self.assertEqual(plan_handle.handles[0].candidate_id, "memory.copy_cast_cleanup")

    def test_copy_cast_cleanup_handler_applies_and_reverts_explicit_patch(self):
        candidate = get_candidate("memory.copy_cast_cleanup")
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "model.py"
            target.write_text("x = tensor.to('npu')\n")
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "memory.copy_cast_cleanup.patch"
            patch.write_text(
                """diff --git a/model.py b/model.py
--- a/model.py
+++ b/model.py
@@ -1 +1 @@
-x = tensor.to('npu')
+x = tensor
"""
            )
            context = ActionContext(
                repo_dir=repo,
                workspace=Path(tmp) / "workspace",
                metadata={"patches": {"memory.copy_cast_cleanup": str(patch)}},
            )
            handle = dispatcher.apply_candidate(candidate, context, dry_run=False)
            self.assertEqual(handle.status, "applied")
            self.assertTrue(handle.reversible)
            self.assertEqual(target.read_text(), "x = tensor\n")

            dispatcher.revert(handle, context)
            self.assertEqual(target.read_text(), "x = tensor.to('npu')\n")

    def test_copy_cast_cleanup_patch_actor_generates_reviewed_literal_patch(self):
        actor = CopyCastCleanupPatchActor()
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "model.py"
            target.write_text("def forward(tensor):\n    return tensor.to('npu')\n")
            generated = actor.generate(
                repo_dir=repo,
                workspace=Path(tmp) / "workspace",
                metadata={
                    "target_file": "model.py",
                    "old": "return tensor.to('npu')",
                    "new": "return tensor",
                    "function": "forward",
                    "reason": "remove redundant device cast",
                },
            )
            patch_text = generated.patch_file.read_text()

        self.assertIn("diff --git a/model.py b/model.py", patch_text)
        self.assertIn("-    return tensor.to('npu')", patch_text)
        self.assertIn("+    return tensor", patch_text)
        self.assertEqual(generated.patch_locations[0]["file"], "model.py")
        self.assertEqual(generated.patch_locations[0]["function"], "forward")
        self.assertEqual(generated.patch_locations[0]["line"], 2)

    def test_copy_cast_cleanup_patch_actor_rejects_ambiguous_replacement(self):
        actor = CopyCastCleanupPatchActor()
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            (repo / "model.py").write_text("x = tensor.to('npu')\ny = tensor.to('npu')\n")
            with self.assertRaises(CopyCastCleanupPatchActorError) as raised:
                actor.generate(
                    repo_dir=repo,
                    workspace=Path(tmp) / "workspace",
                    metadata={
                        "target_file": "model.py",
                        "old": "tensor.to('npu')",
                        "new": "tensor",
                    },
                )

        self.assertIn("ambiguous", str(raised.exception))

    def test_copy_cast_cleanup_handler_can_apply_patch_from_framework_actor(self):
        candidate = get_candidate("memory.copy_cast_cleanup")
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "model.py"
            target.write_text("def forward(tensor):\n    return tensor.to('npu')\n")
            context = ActionContext(
                repo_dir=repo,
                workspace=Path(tmp) / "workspace",
                metadata={
                    "patch_actors": {
                        "memory.copy_cast_cleanup": {
                            "target_file": "model.py",
                            "old": "return tensor.to('npu')",
                            "new": "return tensor",
                            "function": "forward",
                            "reason": "remove redundant device cast",
                        },
                    },
                },
            )
            handle = dispatcher.apply_candidate(candidate, context, dry_run=False)

            self.assertEqual(target.read_text(), "def forward(tensor):\n    return tensor\n")
            self.assertEqual(handle.artifacts["modified_files"], "model.py")
            self.assertEqual(handle.artifacts["patch_actor"], "copy_cast_cleanup.literal_replace.v1")
            self.assertTrue(Path(handle.artifacts["generated_patch"]).exists())
            self.assertEqual(handle.artifacts["patch_locations"][0]["function"], "forward")

            dispatcher.revert(handle, context)
            self.assertEqual(target.read_text(), "def forward(tensor):\n    return tensor.to('npu')\n")

    def test_copy_cast_cleanup_handler_prefers_explicit_patch_over_actor(self):
        candidate = get_candidate("memory.copy_cast_cleanup")
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "model.py"
            target.write_text("x = tensor.to('npu')\n")
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "memory.copy_cast_cleanup.patch"
            patch.write_text(
                """diff --git a/model.py b/model.py
--- a/model.py
+++ b/model.py
@@ -1 +1 @@
-x = tensor.to('npu')
+x = explicit_tensor
"""
            )
            context = ActionContext(
                repo_dir=repo,
                workspace=Path(tmp) / "workspace",
                metadata={
                    "patches": {"memory.copy_cast_cleanup": str(patch)},
                    "patch_actors": {
                        "memory.copy_cast_cleanup": {
                            "target_file": "model.py",
                            "old": "x = tensor.to('npu')",
                            "new": "x = actor_tensor",
                        },
                    },
                },
            )
            handle = dispatcher.apply_candidate(candidate, context, dry_run=False)

            self.assertEqual(target.read_text(), "x = explicit_tensor\n")
            self.assertNotIn("generated_patch", handle.artifacts)

            dispatcher.revert(handle, context)
            self.assertEqual(target.read_text(), "x = tensor.to('npu')\n")

    def test_attention_mask_cache_handler_applies_and_reverts_explicit_patch(self):
        candidate = get_candidate("attention.mask_cache")
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "attention.py"
            target.write_text("mask = build_attention_mask(seq_len)\n")
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "attention.mask_cache.patch"
            patch.write_text(
                """diff --git a/attention.py b/attention.py
--- a/attention.py
+++ b/attention.py
@@ -1 +1 @@
-mask = build_attention_mask(seq_len)
+mask = get_cached_attention_mask(seq_len)
"""
            )
            context = ActionContext(
                repo_dir=repo,
                workspace=Path(tmp) / "workspace",
                metadata={"patches": {"attention.mask_cache": str(patch)}},
            )
            handle = dispatcher.apply_candidate(candidate, context, dry_run=False)
            self.assertEqual(handle.status, "applied")
            self.assertTrue(handle.reversible)
            self.assertEqual(handle.artifacts["modified_files"], "attention.py")
            self.assertIn("patch_sha256", handle.artifacts)
            self.assertEqual(target.read_text(), "mask = get_cached_attention_mask(seq_len)\n")

            dispatcher.revert(handle, context)
            self.assertEqual(target.read_text(), "mask = build_attention_mask(seq_len)\n")

    def test_attention_mask_cache_execute_requires_explicit_patch(self):
        candidate = get_candidate("attention.mask_cache")
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            context = ActionContext(repo_dir=Path(tmp), workspace=Path(tmp) / "workspace")
            with self.assertRaises(ActionNotImplementedError) as raised:
                dispatcher.apply_candidate(candidate, context, dry_run=False)
        self.assertIn("attention.mask_cache requires an explicit patch file", str(raised.exception))

    def test_fused_rmsnorm_handler_applies_and_reverts_explicit_patch(self):
        candidate = get_candidate("operator.fused_rmsnorm")
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "modeling.py"
            target.write_text(
                "variance = hidden_states.pow(2).mean(-1, keepdim=True)\n"
                "hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)\n"
            )
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "operator.fused_rmsnorm.patch"
            patch.write_text(
                """diff --git a/modeling.py b/modeling.py
--- a/modeling.py
+++ b/modeling.py
@@ -1,2 +1,2 @@
-variance = hidden_states.pow(2).mean(-1, keepdim=True)
-hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
+# fused RMSNorm path with original fallback is supplied by reviewed patch
+hidden_states = fused_rmsnorm(hidden_states)
"""
            )
            context = ActionContext(
                repo_dir=repo,
                workspace=Path(tmp) / "workspace",
                metadata={"patches": {"operator.fused_rmsnorm": str(patch)}},
            )
            handle = dispatcher.apply_candidate(candidate, context, dry_run=False)
            self.assertEqual(handle.status, "applied")
            self.assertTrue(handle.reversible)
            self.assertEqual(handle.artifacts["modified_files"], "modeling.py")
            self.assertIn("patch_sha256", handle.artifacts)
            self.assertIn("fused_rmsnorm", target.read_text())

            dispatcher.revert(handle, context)
            self.assertIn("torch.rsqrt", target.read_text())

    def test_fused_swiglu_handler_applies_and_reverts_explicit_patch(self):
        candidate = get_candidate("operator.fused_swiglu")
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "mlp.py"
            target.write_text("hidden = torch.nn.functional.silu(gate) * up\n")
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "operator.fused_swiglu.patch"
            patch.write_text(
                """diff --git a/mlp.py b/mlp.py
--- a/mlp.py
+++ b/mlp.py
@@ -1 +1 @@
-hidden = torch.nn.functional.silu(gate) * up
+hidden = fused_swiglu(gate, up)
"""
            )
            context = ActionContext(
                repo_dir=repo,
                workspace=Path(tmp) / "workspace",
                metadata={"patches": {"operator.fused_swiglu": str(patch)}},
            )
            handle = dispatcher.apply_candidate(candidate, context, dry_run=False)
            self.assertEqual(handle.status, "applied")
            self.assertTrue(handle.reversible)
            self.assertEqual(handle.artifacts["modified_files"], "mlp.py")
            self.assertEqual(target.read_text(), "hidden = fused_swiglu(gate, up)\n")

            dispatcher.revert(handle, context)
            self.assertEqual(target.read_text(), "hidden = torch.nn.functional.silu(gate) * up\n")

    def test_fused_rmsnorm_execute_requires_explicit_patch(self):
        candidate = get_candidate("operator.fused_rmsnorm")
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            context = ActionContext(repo_dir=Path(tmp), workspace=Path(tmp) / "workspace")
            with self.assertRaises(ActionNotImplementedError) as raised:
                dispatcher.apply_candidate(candidate, context, dry_run=False)
        self.assertIn("operator.fused_rmsnorm requires an explicit patch file", str(raised.exception))

    def test_copy_cast_cleanup_handler_rejects_unapplicable_patch_before_modifying_files(self):
        candidate = get_candidate("memory.copy_cast_cleanup")
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "model.py"
            target.write_text("x = tensor.to('npu')\n")
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "memory.copy_cast_cleanup.patch"
            patch.write_text(
                """diff --git a/model.py b/model.py
--- a/model.py
+++ b/model.py
@@ -1 +1 @@
-x = other_tensor.to('npu')
+x = tensor
"""
            )
            context = ActionContext(
                repo_dir=repo,
                workspace=Path(tmp) / "workspace",
                metadata={"patches": {"memory.copy_cast_cleanup": str(patch)}},
            )
            with self.assertRaises(ActionNotImplementedError) as raised:
                dispatcher.apply_candidate(candidate, context, dry_run=False)

            self.assertIn("git apply --check failed", str(raised.exception))
            self.assertEqual(target.read_text(), "x = tensor.to('npu')\n")
            backup_dir = Path(tmp) / "workspace" / "actions" / "memory.copy_cast_cleanup" / "backups"
            self.assertFalse((backup_dir / "model.py").exists())

    def test_copy_cast_cleanup_handler_reports_revert_failure(self):
        candidate = get_candidate("memory.copy_cast_cleanup")
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            target = repo / "model.py"
            target.write_text("x = tensor.to('npu')\n")
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "memory.copy_cast_cleanup.patch"
            patch.write_text(
                """diff --git a/model.py b/model.py
--- a/model.py
+++ b/model.py
@@ -1 +1 @@
-x = tensor.to('npu')
+x = tensor
"""
            )
            context = ActionContext(
                repo_dir=repo,
                workspace=Path(tmp) / "workspace",
                metadata={"patches": {"memory.copy_cast_cleanup": str(patch)}},
            )
            handle = dispatcher.apply_candidate(candidate, context, dry_run=False)
            backup = Path(handle.artifacts["backup_dir"]) / "model.py"
            backup.unlink()

            with self.assertRaises(ActionNotImplementedError) as raised:
                dispatcher.revert(handle, context)

            self.assertIn("missing backup", str(raised.exception))
            self.assertEqual(target.read_text(), "x = tensor\n")

    def test_copy_cast_cleanup_handler_accepts_relative_repo_dir(self):
        candidate = get_candidate("memory.copy_cast_cleanup")
        dispatcher = ActionDispatcher()
        smoke_root = Path("workspace") / "test_relative_repo_dir"
        if smoke_root.exists():
            shutil.rmtree(smoke_root)
        try:
            repo = smoke_root / "repo"
            repo.mkdir(parents=True)
            target = repo / "model.py"
            target.write_text("x = tensor.to('npu')\n")
            patch_dir = smoke_root / "patches"
            patch_dir.mkdir()
            patch = patch_dir / "memory.copy_cast_cleanup.patch"
            patch.write_text(
                """diff --git a/model.py b/model.py
--- a/model.py
+++ b/model.py
@@ -1 +1 @@
-x = tensor.to('npu')
+x = tensor
"""
            )
            context = ActionContext(
                repo_dir=repo,
                workspace=smoke_root / "workspace",
                metadata={"patches": {"memory.copy_cast_cleanup": str(patch)}},
            )
            handle = dispatcher.apply_candidate(candidate, context, dry_run=False)
            self.assertEqual(handle.artifacts["modified_files"], "model.py")
            self.assertEqual(target.read_text(), "x = tensor\n")
            dispatcher.revert(handle, context)
            self.assertEqual(target.read_text(), "x = tensor.to('npu')\n")
        finally:
            if smoke_root.exists():
                shutil.rmtree(smoke_root)

    def test_copy_cast_cleanup_execute_requires_explicit_patch(self):
        candidate = get_candidate("memory.copy_cast_cleanup")
        dispatcher = ActionDispatcher()
        with tempfile.TemporaryDirectory() as tmp:
            context = ActionContext(repo_dir=Path(tmp), workspace=Path(tmp) / "workspace")
            with self.assertRaises(ActionNotImplementedError):
                dispatcher.apply_candidate(candidate, context, dry_run=False)


class PatchSnapshotTests(unittest.TestCase):
    """Tests for patch snapshot integration in session layout recorder."""

    def _make_session_paths(self, tmp: str) -> SessionPaths:
        return SessionPaths(
            root=Path(tmp) / "model_level_runs",
            model_slug="unit",
            scenario_slug="bs1_fp16_npu",
            session_id="session_001",
        )

    def _run_pipeline_with_session_recorder(
        self,
        tmp: str,
        *,
        verify_result: tuple[bool, dict] = (True, {}),
        min_gain: float = 0.05,
        after_tpot: float = 8.0,
    ) -> tuple[Path, SessionPaths, "OptimizationState"]:
        from model_level_pipeline.core.state import OptimizationState

        scenario = Scenario(model_name="unit")
        objective = Objective(primary_metric="tpot_ms", min_gain=min_gain, max_rounds=1)
        state = OptimizationState(state_id="state", model_id="unit")
        state.facts.add("device:npu")
        candidate = get_candidate("memory.copy_cast_cleanup")
        analyses = iter([
            AnalysisReport(
                profile_id="before",
                scenario=scenario,
                metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
                hotspots=(Hotspot("copy_cast", 0.5),),
                bottlenecks=(Bottleneck("copy_cast", Phase.E2E, 0.5, 0.95, ("snapshot test",), ("copy_cast_cleanup",)),),
                facts=frozenset({"device:npu"}),
            ),
            AnalysisReport(
                profile_id="after",
                scenario=scenario,
                metrics={"tpot_ms": Metric("tpot_ms", after_tpot, "ms", Direction.LOWER_IS_BETTER)},
                hotspots=(Hotspot("copy_cast", 0.2),),
                facts=frozenset({"device:npu"}),
            ),
        ])

        repo = Path(tmp) / "repo"
        repo.mkdir()
        target = repo / "model.py"
        target.write_text("x = tensor.to('npu')\n")
        patch_dir = Path(tmp) / "patches"
        patch_dir.mkdir()
        patch = patch_dir / "memory.copy_cast_cleanup.patch"
        patch.write_text(
            "diff --git a/model.py b/model.py\n"
            "--- a/model.py\n"
            "+++ b/model.py\n"
            "@@ -1 +1 @@\n"
            "-x = tensor.to('npu')\n"
            "+x = tensor\n"
        )

        session_paths = self._make_session_paths(tmp)
        from model_level_pipeline.executors.experiment_runner import build_optimization_pipeline

        dispatcher = ActionDispatcher()
        context = ActionContext(
            repo_dir=repo,
            workspace=session_paths.session_dir,
            metadata={"patches": {"memory.copy_cast_cleanup": str(patch)}},
        )
        pipeline = build_optimization_pipeline(
            run_dir=repo,
            scenario=scenario,
            objective=objective,
            workspace=session_paths.session_dir,
            session_paths=session_paths,
            profile_fn=lambda: (_ for _ in ()).throw(RuntimeError("unused")),
            analysis_fn=lambda: next(analyses),
            after_analysis_fn=lambda: next(analyses),
            apply_fn=build_dispatch_apply_fn(dispatcher, context, dry_run=False),
            revert_fn=build_dispatch_revert_fn(dispatcher, context),
            verify_fn=lambda: verify_result,
            registry=[candidate],
            state=state,
        )
        final_state = pipeline.run()
        return patch, session_paths, final_state

    def test_session_recorder_writes_patch_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            _patch, session_paths, _state = self._run_pipeline_with_session_recorder(tmp)
            latest = json.loads(session_paths.latest_experiment_json.read_text())
            exp_dir = session_paths.session_dir / latest["experiment_dir"]
            actions_dir = exp_dir / "apply" / "actions" / "memory_copy_cast_cleanup"
            self.assertTrue((actions_dir / "patch.patch").exists())
            self.assertTrue((actions_dir / "patch_manifest.json").exists())

    def test_patch_manifest_is_complete_and_replayable(self):
        with tempfile.TemporaryDirectory() as tmp:
            _patch, session_paths, _state = self._run_pipeline_with_session_recorder(tmp)
            latest = json.loads(session_paths.latest_experiment_json.read_text())
            exp_dir = session_paths.session_dir / latest["experiment_dir"]
            manifest = json.loads(
                (exp_dir / "apply" / "actions" / "memory_copy_cast_cleanup" / "patch_manifest.json").read_text()
            )
            for field in (
                "action_id",
                "candidate_id",
                "source_patch",
                "recorded_patch",
                "patch_sha256",
                "recorded_patch_sha256",
                "modified_files",
                "backup_dir",
                "final_status",
            ):
                self.assertIn(field, manifest, f"Missing field: {field}")
            self.assertEqual(manifest["action_id"], "memory.copy_cast_cleanup")
            self.assertEqual(manifest["candidate_id"], "memory.copy_cast_cleanup")
            self.assertIsNotNone(manifest["patch_sha256"])
            self.assertIsNotNone(manifest["recorded_patch_sha256"])
            self.assertEqual(manifest["schema_version"], 1)
            self.assertEqual(manifest["recorded_patch"], "apply/actions/memory_copy_cast_cleanup/patch.patch")
            self.assertFalse(Path(manifest["recorded_patch"]).is_absolute())
            self.assertTrue(Path(manifest["recorded_patch_abs"]).is_absolute())
            self.assertIn("model.py", manifest["modified_files"])

            result = json.loads((exp_dir / "result.json").read_text())
            handle_artifacts = result["artifacts"]["plan_handle"]["handles"][0]["artifacts"]
            self.assertEqual(handle_artifacts["recorded_patch"], manifest["recorded_patch"])
            self.assertEqual(
                handle_artifacts["patch_manifest"],
                "apply/actions/memory_copy_cast_cleanup/patch_manifest.json",
            )
            self.assertEqual(handle_artifacts["patch_snapshot_status"], "archived")

    def test_source_patch_change_does_not_affect_recorded_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            source_patch, session_paths, _state = self._run_pipeline_with_session_recorder(tmp)
            latest = json.loads(session_paths.latest_experiment_json.read_text())
            exp_dir = session_paths.session_dir / latest["experiment_dir"]
            snapshot_dir = exp_dir / "apply" / "actions" / "memory_copy_cast_cleanup"
            manifest = json.loads((snapshot_dir / "patch_manifest.json").read_text())
            recorded_sha = manifest["recorded_patch_sha256"]
            recorded_content = (snapshot_dir / "patch.patch").read_text()

            source_patch.write_text("modified after experiment\n")

            self.assertEqual((snapshot_dir / "patch.patch").read_text(), recorded_content)
            import hashlib
            digest = hashlib.sha256((snapshot_dir / "patch.patch").read_bytes()).hexdigest()
            self.assertEqual(digest, recorded_sha)

    def test_move_on_revert_also_saves_patch_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            _patch, session_paths, final_state = self._run_pipeline_with_session_recorder(
                tmp, after_tpot=9.99,
            )
            self.assertIn("memory.copy_cast_cleanup", final_state.moved_on_candidates)
            latest = json.loads(session_paths.latest_experiment_json.read_text())
            exp_dir = session_paths.session_dir / latest["experiment_dir"]
            snapshot_dir = exp_dir / "apply" / "actions" / "memory_copy_cast_cleanup"
            self.assertTrue((snapshot_dir / "patch.patch").exists())
            manifest = json.loads((snapshot_dir / "patch_manifest.json").read_text())
            self.assertEqual(manifest["final_status"], "reverted")
            self.assertEqual(manifest["snapshot_status"], "archived")

    def test_no_patch_artifact_does_not_crash_recorder(self):
        scenario = Scenario(model_name="unit")
        state = OptimizationState(state_id="state", model_id="unit")
        plan = Plan(
            id="plan_unit",
            candidates=(get_candidate("memory.copy_cast_cleanup"),),
            reason="unit",
            expected_gain=0.1,
            expected_risk=0.1,
            expected_cost=0.1,
        )
        experiment = Experiment(
            id="exp_unit",
            parent_state_id="root",
            plan=plan,
            scenario=scenario,
        )
        experiment.result = Result(
            experiment_id="exp_unit",
            candidate_ids=("memory.copy_cast_cleanup",),
            correctness_pass=True,
            correctness_metrics={},
            before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", 8.0, "ms", Direction.LOWER_IS_BETTER)},
            artifacts={},
        )
        state.register_experiment(experiment)
        with tempfile.TemporaryDirectory() as tmp:
            session_paths = SessionPaths(
                root=Path(tmp) / "model_level_runs",
                model_slug="unit",
                scenario_slug="bs1_fp16_npu",
                session_id="session_001",
            )
            recorder = JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)
            baseline = Experiment(
                id="exp_baseline",
                parent_state_id="root",
                plan=Plan(id="baseline", candidates=(), reason="baseline", expected_gain=0.0, expected_risk=0.0, expected_cost=0.0),
                scenario=scenario,
            )
            recorder(baseline, state)
            recorder(experiment, state)

            exp_paths = session_paths.experiment(
                "exp_unit",
                "memory.copy_cast_cleanup",
                directory_name="exp_unit_memory_copy_cast_cleanup",
            )
            self.assertTrue(exp_paths.result_json.exists())
            actions_dir = exp_paths.actions_dir
            self.assertFalse(actions_dir.exists())

    def test_multi_handle_plan_archives_each_patch_snapshot(self):
        scenario = Scenario(model_name="unit")
        state = OptimizationState(state_id="state", model_id="unit")
        memory_candidate = get_candidate("memory.copy_cast_cleanup")
        attention_candidate = get_candidate("attention.mask_cache")
        plan = Plan(
            id="plan_multi",
            candidates=(memory_candidate, attention_candidate),
            reason="unit",
            expected_gain=0.1,
            expected_risk=0.1,
            expected_cost=0.1,
        )
        experiment = Experiment(
            id="exp_multi",
            parent_state_id="root",
            plan=plan,
            scenario=scenario,
        )
        state.register_experiment(experiment)

        with tempfile.TemporaryDirectory() as tmp:
            patch_dir = Path(tmp) / "patches"
            patch_dir.mkdir()
            memory_patch = patch_dir / "memory.patch"
            attention_patch = patch_dir / "attention.patch"
            memory_patch.write_text("diff --git a/model.py b/model.py\n")
            attention_patch.write_text("diff --git a/attention.py b/attention.py\n")
            experiment.result = Result(
                experiment_id="exp_multi",
                candidate_ids=("memory.copy_cast_cleanup", "attention.mask_cache"),
                correctness_pass=True,
                correctness_metrics={},
                before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
                after_metrics={"tpot_ms": Metric("tpot_ms", 8.0, "ms", Direction.LOWER_IS_BETTER)},
                artifacts={
                    "plan_handle": {
                        "plan_id": "plan_multi",
                        "handles": [
                            {
                                "action_id": "memory.copy_cast_cleanup",
                                "candidate_id": "memory.copy_cast_cleanup",
                                "status": "applied",
                                "final_status": "kept",
                                "artifacts": {
                                    "patch_file": str(memory_patch),
                                    "source_patch": str(memory_patch),
                                    "patch_sha256": "memory-sha",
                                    "modified_files": "model.py",
                                },
                            },
                            {
                                "action_id": "attention.mask_cache",
                                "candidate_id": "attention.mask_cache",
                                "status": "applied",
                                "final_status": "reverted",
                                "artifacts": {
                                    "patch_file": str(attention_patch),
                                    "source_patch": str(attention_patch),
                                    "patch_sha256": "attention-sha",
                                    "modified_files": "attention.py",
                                },
                            },
                        ],
                    },
                },
            )
            session_paths = self._make_session_paths(tmp)
            recorder = JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)
            recorder(experiment, state)

            exp_paths = session_paths.experiment(
                "exp_multi",
                "memory.copy_cast_cleanup",
                directory_name="exp_multi_memory_copy_cast_cleanup",
            )
            memory_snapshot = exp_paths.actions_dir / "memory_copy_cast_cleanup"
            attention_snapshot = exp_paths.actions_dir / "attention_mask_cache"
            memory_patch_exists = (memory_snapshot / "patch.patch").exists()
            attention_patch_exists = (attention_snapshot / "patch.patch").exists()
            memory_manifest = json.loads((memory_snapshot / "patch_manifest.json").read_text())
            attention_manifest = json.loads((attention_snapshot / "patch_manifest.json").read_text())
            result = json.loads(exp_paths.result_json.read_text())

        self.assertTrue(memory_patch_exists)
        self.assertTrue(attention_patch_exists)
        self.assertEqual(memory_manifest["action_index"], 0)
        self.assertEqual(attention_manifest["action_index"], 1)
        self.assertEqual(
            result["artifacts"]["plan_handle"]["handles"][0]["artifacts"]["patch_manifest"],
            "apply/actions/memory_copy_cast_cleanup/patch_manifest.json",
        )
        self.assertEqual(
            result["artifacts"]["plan_handle"]["handles"][1]["artifacts"]["patch_manifest"],
            "apply/actions/attention_mask_cache/patch_manifest.json",
        )

    def test_applied_handle_missing_patch_artifact_records_snapshot_error(self):
        scenario = Scenario(model_name="unit")
        state = OptimizationState(state_id="state", model_id="unit")
        candidate = get_candidate("memory.copy_cast_cleanup")
        plan = Plan(
            id="plan_missing_patch",
            candidates=(candidate,),
            reason="unit",
            expected_gain=0.1,
            expected_risk=0.1,
            expected_cost=0.1,
        )
        experiment = Experiment(
            id="exp_missing_patch",
            parent_state_id="root",
            plan=plan,
            scenario=scenario,
        )
        experiment.result = Result(
            experiment_id="exp_missing_patch",
            candidate_ids=("memory.copy_cast_cleanup",),
            correctness_pass=True,
            correctness_metrics={},
            before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", 8.0, "ms", Direction.LOWER_IS_BETTER)},
            artifacts={
                "plan_handle": {
                    "plan_id": "plan_missing_patch",
                    "handles": [
                        {
                            "action_id": "memory.copy_cast_cleanup",
                            "candidate_id": "memory.copy_cast_cleanup",
                            "status": "applied",
                            "final_status": "revert_failed",
                            "artifacts": {
                                "patch_sha256": "missing-sha",
                                "modified_files": "model.py",
                            },
                        },
                    ],
                },
            },
        )
        state.register_experiment(experiment)
        with tempfile.TemporaryDirectory() as tmp:
            source_patch = Path(tmp) / "source.patch"
            source_patch.write_text("source patch should not be used for applied handles\n")
            experiment.result.artifacts["plan_handle"]["handles"][0]["artifacts"]["source_patch"] = str(source_patch)
            session_paths = self._make_session_paths(tmp)
            recorder = JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)
            recorder(experiment, state)
            exp_paths = session_paths.experiment(
                "exp_missing_patch",
                "memory.copy_cast_cleanup",
                directory_name="exp_missing_patch_memory_copy_cast_cleanup",
            )
            snapshot_dir = exp_paths.actions_dir / "memory_copy_cast_cleanup"
            snapshot_patch_exists = (snapshot_dir / "patch.patch").exists()
            manifest = json.loads((snapshot_dir / "patch_manifest.json").read_text())
            result = json.loads(exp_paths.result_json.read_text())

        self.assertFalse(snapshot_patch_exists)
        self.assertEqual(manifest["snapshot_status"], "missing_patch_artifact")
        self.assertIn("snapshot_error", manifest)
        handle_artifacts = result["artifacts"]["plan_handle"]["handles"][0]["artifacts"]
        self.assertEqual(handle_artifacts["patch_snapshot_status"], "missing_patch_artifact")
        self.assertIn("patch_snapshot_error", handle_artifacts)

    def test_single_action_handle_archives_patch_snapshot_and_timeline_action(self):
        scenario = Scenario(model_name="unit")
        state = OptimizationState(state_id="state", model_id="unit")
        candidate = get_candidate("memory.copy_cast_cleanup")
        plan = Plan(
            id="plan_action_handle",
            candidates=(candidate,),
            reason="unit",
            expected_gain=0.1,
            expected_risk=0.1,
            expected_cost=0.1,
        )
        experiment = Experiment(
            id="exp_action_handle",
            parent_state_id="root",
            plan=plan,
            scenario=scenario,
        )
        state.register_experiment(experiment)
        with tempfile.TemporaryDirectory() as tmp:
            patch = Path(tmp) / "action.patch"
            patch.write_text("diff --git a/model.py b/model.py\n")
            experiment.result = Result(
                experiment_id="exp_action_handle",
                candidate_ids=("memory.copy_cast_cleanup",),
                correctness_pass=True,
                correctness_metrics={},
                before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
                after_metrics={"tpot_ms": Metric("tpot_ms", 8.0, "ms", Direction.LOWER_IS_BETTER)},
                verdict=Verdict.KEEP,
                artifacts={
                    "action_handle": ActionHandle(
                        action_id="memory.copy_cast_cleanup",
                        candidate_id="memory.copy_cast_cleanup",
                        status="applied",
                        artifacts={
                            "patch_file": str(patch),
                            "source_patch": str(patch),
                            "patch_sha256": "single-sha",
                            "modified_files": "model.py",
                        },
                        final_status="kept",
                    ),
                },
            )
            session_paths = self._make_session_paths(tmp)
            recorder = JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)
            recorder(experiment, state)
            exp_paths = session_paths.experiment(
                "exp_action_handle",
                "memory.copy_cast_cleanup",
                directory_name="exp_action_handle_memory_copy_cast_cleanup",
            )
            snapshot_dir = exp_paths.actions_dir / "memory_copy_cast_cleanup"
            snapshot_patch_exists = (snapshot_dir / "patch.patch").exists()
            manifest = json.loads((snapshot_dir / "patch_manifest.json").read_text())
            result = json.loads(exp_paths.result_json.read_text())
            timeline = json.loads(session_paths.timeline_json.read_text())

        entry = timeline["experiments"][0]
        self.assertTrue(snapshot_patch_exists)
        self.assertEqual(manifest["snapshot_status"], "archived")
        self.assertEqual(result["artifacts"]["action_handle"]["artifacts"]["patch_snapshot_status"], "archived")
        self.assertEqual(result["artifacts"]["action_handle"]["artifacts"]["patch_manifest"], "apply/actions/memory_copy_cast_cleanup/patch_manifest.json")
        self.assertEqual(entry["action_ids"], ["memory.copy_cast_cleanup"])
        self.assertEqual(entry["patch_snapshot_status"], "archived")
        self.assertEqual(entry["final_status"], "kept")

    def test_patch_location_hints_are_archived_and_reported(self):
        scenario = Scenario(model_name="unit")
        state = OptimizationState(state_id="state", model_id="unit")
        candidate = get_candidate("memory.copy_cast_cleanup")
        plan = Plan(
            id="plan_location_hint",
            candidates=(candidate,),
            reason="unit",
            expected_gain=0.1,
            expected_risk=0.1,
            expected_cost=0.1,
        )
        experiment = Experiment(
            id="exp_location_hint",
            parent_state_id="root",
            plan=plan,
            scenario=scenario,
        )
        state.register_experiment(experiment)
        with tempfile.TemporaryDirectory() as tmp:
            patch = Path(tmp) / "location.patch"
            patch.write_text("diff --git a/model.py b/model.py\n")
            experiment.result = Result(
                experiment_id="exp_location_hint",
                candidate_ids=("memory.copy_cast_cleanup",),
                correctness_pass=True,
                correctness_metrics={},
                before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
                after_metrics={"tpot_ms": Metric("tpot_ms", 8.0, "ms", Direction.LOWER_IS_BETTER)},
                verdict=Verdict.KEEP,
                artifacts={
                    "action_handle": ActionHandle(
                        action_id="memory.copy_cast_cleanup",
                        candidate_id="memory.copy_cast_cleanup",
                        status="applied",
                        patch_plan=None,
                        artifacts={
                            "patch_file": str(patch),
                            "source_patch": str(patch),
                            "patch_sha256": "location-sha",
                            "modified_files": "model.py",
                            "patch_locations": [
                                {
                                    "file": "model.py",
                                    "function": "forward",
                                    "line": 42,
                                    "reason": "remove redundant cast",
                                },
                            ],
                        },
                        final_status="kept",
                    ),
                },
            )
            session_paths = self._make_session_paths(tmp)
            recorder = JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)
            recorder(experiment, state)
            exp_paths = session_paths.experiment(
                "exp_location_hint",
                "memory.copy_cast_cleanup",
                directory_name="exp_location_hint_memory_copy_cast_cleanup",
            )
            manifest = json.loads(
                (exp_paths.actions_dir / "memory_copy_cast_cleanup" / "patch_manifest.json").read_text()
            )
            patch_points = session_paths.patch_points_md.read_text()

        self.assertEqual(manifest["patch_locations"], ["model.py::forward:42 (remove redundant cast)"])
        self.assertIn("- Suggested patch location: model.py, model.py::forward:42 (remove redundant cast)", patch_points)


class RecordingEvidenceTests(unittest.TestCase):
    """Tests for verify/measure evidence files in session layout recorder."""

    def _make_session_paths(self, tmp: str) -> SessionPaths:
        return SessionPaths(
            root=Path(tmp) / "model_level_runs",
            model_slug="unit",
            scenario_slug="bs1_fp16_npu",
            session_id="session_001",
        )

    def _make_experiment(self, result: Result) -> tuple[Experiment, OptimizationState]:
        scenario = Scenario(model_name="unit")
        plan = Plan(
            id="plan_unit",
            candidates=(get_candidate("memory.copy_cast_cleanup"),),
            reason="unit",
            expected_gain=0.1,
            expected_risk=0.1,
            expected_cost=0.1,
        )
        experiment = Experiment(
            id=result.experiment_id,
            parent_state_id="root",
            plan=plan,
            scenario=scenario,
        )
        experiment.result = result
        state = OptimizationState(state_id="state", model_id="unit")
        state.register_experiment(experiment)
        return experiment, state

    def _record_result(self, tmp: str, result: Result) -> tuple[dict, dict, dict]:
        experiment, state = self._make_experiment(result)
        session_paths = self._make_session_paths(tmp)
        recorder = JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)
        recorder(experiment, state)
        exp_paths = session_paths.experiment(
            result.experiment_id,
            "memory.copy_cast_cleanup",
            directory_name=f"{result.experiment_id}_memory_copy_cast_cleanup",
        )
        correctness = json.loads(exp_paths.correctness_json.read_text())
        measure = json.loads(exp_paths.measure_json.read_text())
        recorded_result = json.loads(exp_paths.result_json.read_text())
        return correctness, measure, recorded_result

    def test_keep_writes_correctness_and_measure_summaries(self):
        result = Result(
            experiment_id="exp_keep",
            candidate_ids=("memory.copy_cast_cleanup",),
            correctness_pass=True,
            correctness_metrics={"cosine": Metric("cosine", 1.0, "", Direction.HIGHER_IS_BETTER)},
            before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", 8.0, "ms", Direction.LOWER_IS_BETTER)},
            verdict=Verdict.KEEP,
            verdict_reason="improved",
        )
        with tempfile.TemporaryDirectory() as tmp:
            correctness, measure, _recorded_result = self._record_result(tmp, result)

        self.assertTrue(correctness["correctness_pass"])
        self.assertEqual(correctness["metrics"]["cosine"]["value"], 1.0)
        self.assertEqual(correctness["verdict"], "keep")
        self.assertEqual(measure["measure_status"], "succeeded")
        self.assertIsNone(measure["measure_error"])
        self.assertTrue(measure["after_metrics_valid"])
        self.assertEqual(measure["after_metrics"]["tpot_ms"]["value"], 8.0)

    def test_correctness_revert_writes_skipped_measure_summary(self):
        result = Result(
            experiment_id="exp_correctness_fail",
            candidate_ids=("memory.copy_cast_cleanup",),
            correctness_pass=False,
            correctness_metrics={"cosine": Metric("cosine", 0.1, "", Direction.HIGHER_IS_BETTER)},
            before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics_valid=False,
            after_metrics_source="before_metrics_fallback",
            error="correctness failed",
            failure_stage="verify",
            failure_scope="correctness",
            retryable=False,
            verdict=Verdict.REVERT,
            verdict_reason="correctness failed",
        )
        with tempfile.TemporaryDirectory() as tmp:
            correctness, measure, _recorded_result = self._record_result(tmp, result)

        self.assertFalse(correctness["correctness_pass"])
        self.assertEqual(correctness["failure_stage"], "verify")
        self.assertEqual(correctness["failure_scope"], "correctness")
        self.assertEqual(measure["measure_status"], "skipped_correctness_failed")
        self.assertFalse(measure["after_metrics_valid"])
        self.assertEqual(measure["after_metrics_source"], "before_metrics_fallback")

    def test_apply_failure_writes_apply_skipped_measure_summary(self):
        result = Result(
            experiment_id="exp_apply_fail",
            candidate_ids=("memory.copy_cast_cleanup",),
            correctness_pass=False,
            correctness_metrics={},
            before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics_valid=False,
            after_metrics_source="before_metrics_fallback",
            error="apply failed",
            failure_stage="apply",
            failure_scope="infrastructure",
            retryable=True,
            verdict=Verdict.REVERT,
            verdict_reason="apply failed",
        )
        with tempfile.TemporaryDirectory() as tmp:
            correctness, measure, _recorded_result = self._record_result(tmp, result)

        self.assertFalse(correctness["correctness_pass"])
        self.assertEqual(correctness["failure_stage"], "apply")
        self.assertEqual(measure["measure_status"], "skipped_apply_failed")
        self.assertEqual(measure["failure_stage"], "apply")
        self.assertTrue(measure["retryable"])

    def test_measure_failure_writes_failed_measure_summary(self):
        result = Result(
            experiment_id="exp_measure_fail",
            candidate_ids=("memory.copy_cast_cleanup",),
            correctness_pass=True,
            correctness_metrics={},
            before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics_valid=False,
            after_metrics_source="before_metrics_fallback",
            error="measurement failed: benchmark timeout",
            measure_error="benchmark timeout",
            failure_stage="measure",
            failure_scope="infrastructure",
            retryable=True,
            verdict=Verdict.REVERT,
            verdict_reason="measurement failed: benchmark timeout",
        )
        with tempfile.TemporaryDirectory() as tmp:
            _correctness, measure, _recorded_result = self._record_result(tmp, result)

        self.assertEqual(measure["measure_status"], "failed")
        self.assertEqual(measure["measure_error"], "benchmark timeout")
        self.assertEqual(measure["failure_stage"], "measure")
        self.assertEqual(measure["failure_scope"], "infrastructure")
        self.assertTrue(measure["retryable"])

    def test_after_analysis_failure_writes_analysis_after_failed_measure_summary(self):
        result = Result(
            experiment_id="exp_after_analysis_fail",
            candidate_ids=("memory.copy_cast_cleanup",),
            correctness_pass=True,
            correctness_metrics={},
            before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics_valid=False,
            after_metrics_source="before_metrics_fallback",
            error="after analysis failed: missing artifact",
            analysis_after_error="missing artifact",
            failure_stage="analysis_after",
            failure_scope="infrastructure",
            retryable=True,
            verdict=Verdict.REVERT,
            verdict_reason="after analysis failed: missing artifact",
        )
        with tempfile.TemporaryDirectory() as tmp:
            _correctness, measure, _recorded_result = self._record_result(tmp, result)

        self.assertEqual(measure["measure_status"], "analysis_after_failed")
        self.assertEqual(measure["analysis_after_error"], "missing artifact")
        self.assertEqual(measure["failure_stage"], "analysis_after")
        self.assertTrue(measure["retryable"])

    def test_legacy_workspace_recorder_does_not_write_session_evidence_layout(self):
        result = Result(
            experiment_id="exp_legacy",
            candidate_ids=("memory.copy_cast_cleanup",),
            correctness_pass=True,
            correctness_metrics={},
            before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", 8.0, "ms", Direction.LOWER_IS_BETTER)},
        )
        experiment, state = self._make_experiment(result)
        with tempfile.TemporaryDirectory() as tmp:
            recorder = JsonExperimentRecorder(Path(tmp))
            recorder(experiment, state)
            exp_dir = Path(tmp) / "experiments" / "exp_legacy"

            self.assertTrue((exp_dir / "result.json").exists())
            self.assertFalse((exp_dir / "verify" / "correctness.json").exists())
            self.assertFalse((exp_dir / "measure" / "measure.json").exists())


class AnalysisSourceArchiveTests(unittest.TestCase):
    """Tests for before/after analysis source archive files."""

    def _make_session_paths(self, tmp: str) -> SessionPaths:
        return SessionPaths(
            root=Path(tmp) / "model_level_runs",
            model_slug="unit",
            scenario_slug="bs1_fp16_npu",
            session_id="session_001",
        )

    def _source(self, stage: str, run_dir: str) -> dict:
        return {
            "stage": stage,
            "run_dir": run_dir,
            "profile_report_path": f"{run_dir}/profile_report.json",
            "optimization_result_path": f"{run_dir}/optimization_result.json",
            "experiments_dir": f"{run_dir}/experiments",
        }

    def _make_result(
        self,
        experiment_id: str,
        *,
        correctness_pass: bool = True,
        measure_error: str | None = None,
        analysis_after_error: str | None = None,
        before_source: dict | None = None,
        after_source: dict | None = None,
    ) -> Result:
        failure_stage = None
        failure_scope = None
        retryable = False
        verdict = Verdict.KEEP
        verdict_reason = "improved"
        if not correctness_pass:
            failure_stage = "verify"
            failure_scope = "correctness"
            verdict = Verdict.REVERT
            verdict_reason = "correctness failed"
        elif measure_error:
            failure_stage = "measure"
            failure_scope = "infrastructure"
            retryable = True
            verdict = Verdict.REVERT
            verdict_reason = f"measurement failed: {measure_error}"
        elif analysis_after_error:
            failure_stage = "analysis_after"
            failure_scope = "infrastructure"
            retryable = True
            verdict = Verdict.REVERT
            verdict_reason = f"after analysis failed: {analysis_after_error}"

        artifacts = {}
        if before_source is not None:
            artifacts["before_analysis_source"] = before_source
        if after_source is not None:
            artifacts["after_analysis_source"] = after_source
        return Result(
            experiment_id=experiment_id,
            candidate_ids=("memory.copy_cast_cleanup",),
            correctness_pass=correctness_pass,
            correctness_metrics={},
            before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", 8.0 if verdict == Verdict.KEEP else 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics_valid=verdict == Verdict.KEEP,
            after_metrics_source=None if verdict == Verdict.KEEP else "before_metrics_fallback",
            measure_error=measure_error,
            analysis_after_error=analysis_after_error,
            failure_stage=failure_stage,
            failure_scope=failure_scope,
            retryable=retryable,
            verdict=verdict,
            verdict_reason=verdict_reason,
            artifacts=artifacts,
        )

    def _record(self, tmp: str, result: Result) -> tuple[ExperimentPaths, dict]:
        scenario = Scenario(model_name="unit")
        plan = Plan(
            id="plan_unit",
            candidates=(get_candidate("memory.copy_cast_cleanup"),),
            reason="unit",
            expected_gain=0.1,
            expected_risk=0.1,
            expected_cost=0.1,
        )
        experiment = Experiment(
            id=result.experiment_id,
            parent_state_id="root",
            plan=plan,
            scenario=scenario,
        )
        experiment.result = result
        state = OptimizationState(state_id="state", model_id="unit")
        state.register_experiment(experiment)
        session_paths = self._make_session_paths(tmp)
        JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)(experiment, state)
        exp_paths = session_paths.experiment(
            result.experiment_id,
            "memory.copy_cast_cleanup",
            directory_name=f"{result.experiment_id}_memory_copy_cast_cleanup",
        )
        recorded_result = json.loads(exp_paths.result_json.read_text())
        return exp_paths, recorded_result

    def test_keep_writes_before_and_after_analysis_sources(self):
        result = self._make_result(
            "exp_source_keep",
            before_source=self._source("before", "/runs/before"),
            after_source=self._source("after", "/runs/after"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            exp_paths, recorded_result = self._record(tmp, result)
            before_source = json.loads((exp_paths.before_dir / "analysis_source.json").read_text())
            after_source = json.loads((exp_paths.after_dir / "analysis_source.json").read_text())
            before_manifest = json.loads((exp_paths.before_artifacts / "manifest.json").read_text())
            after_manifest = json.loads((exp_paths.after_artifacts / "manifest.json").read_text())

        self.assertEqual(before_source["stage"], "before")
        self.assertEqual(before_source["analysis_status"], "succeeded")
        self.assertEqual(before_manifest["run_dir"], "/runs/before")
        self.assertEqual(after_source["stage"], "after")
        self.assertEqual(after_source["analysis_status"], "succeeded")
        self.assertEqual(after_manifest["run_dir"], "/runs/after")
        self.assertEqual(
            recorded_result["artifacts"]["analysis_sources"]["before"]["analysis_source"],
            "before/analysis_source.json",
        )
        self.assertEqual(
            recorded_result["artifacts"]["analysis_sources"]["after"]["run_artifacts_manifest"],
            "after/run_artifacts/manifest.json",
        )

    def test_correctness_failure_writes_only_before_analysis_source(self):
        result = self._make_result(
            "exp_source_correctness_fail",
            correctness_pass=False,
            before_source=self._source("before", "/runs/before"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            exp_paths, _recorded_result = self._record(tmp, result)
            before_exists = (exp_paths.before_dir / "analysis_source.json").exists()
            after_exists = (exp_paths.after_dir / "analysis_source.json").exists()
            after_manifest_exists = (exp_paths.after_artifacts / "manifest.json").exists()

        self.assertTrue(before_exists)
        self.assertFalse(after_exists)
        self.assertFalse(after_manifest_exists)

    def test_measure_failure_writes_only_before_analysis_source(self):
        result = self._make_result(
            "exp_source_measure_fail",
            measure_error="benchmark timeout",
            before_source=self._source("before", "/runs/before"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            exp_paths, _recorded_result = self._record(tmp, result)
            before_exists = (exp_paths.before_dir / "analysis_source.json").exists()
            after_exists = (exp_paths.after_dir / "analysis_source.json").exists()
            after_manifest_exists = (exp_paths.after_artifacts / "manifest.json").exists()

        self.assertTrue(before_exists)
        self.assertFalse(after_exists)
        self.assertFalse(after_manifest_exists)

    def test_after_analysis_failure_with_after_source_writes_failed_after_source(self):
        result = self._make_result(
            "exp_source_after_fail",
            analysis_after_error="after artifact missing",
            before_source=self._source("before", "/runs/before"),
            after_source=self._source("after", "/runs/after"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            exp_paths, _recorded_result = self._record(tmp, result)
            after_source = json.loads((exp_paths.after_dir / "analysis_source.json").read_text())
            after_manifest = json.loads((exp_paths.after_artifacts / "manifest.json").read_text())
            measure = json.loads(exp_paths.measure_json.read_text())

        self.assertEqual(after_source["analysis_status"], "failed")
        self.assertEqual(after_source["analysis_after_error"], "after artifact missing")
        self.assertEqual(after_manifest["run_dir"], "/runs/after")
        self.assertEqual(measure["analysis_after_error"], "after artifact missing")

    def test_after_analysis_failure_uses_existing_after_run_artifacts_source(self):
        result = self._make_result(
            "exp_source_after_fallback",
            analysis_after_error="after artifact missing",
            before_source=self._source("before", "/runs/before"),
        )
        result.artifacts["after_run_artifacts_source"] = self._source("after", "/runs/after-refresh")
        with tempfile.TemporaryDirectory() as tmp:
            exp_paths, recorded_result = self._record(tmp, result)
            after_source = json.loads((exp_paths.after_dir / "analysis_source.json").read_text())
            after_manifest = json.loads((exp_paths.after_artifacts / "manifest.json").read_text())
            measure = json.loads(exp_paths.measure_json.read_text())

        self.assertEqual(after_source["analysis_status"], "failed")
        self.assertEqual(after_source["analysis_after_error"], "after artifact missing")
        self.assertEqual(after_manifest["run_dir"], "/runs/after-refresh")
        self.assertEqual(measure["automation_phase"], "03_apply_model_level_passes")
        self.assertEqual(recorded_result["artifacts"]["analysis_sources"]["after"]["analysis_source"], "after/analysis_source.json")
        self.assertEqual(recorded_result["artifacts"]["automation_phase"], "03_apply_model_level_passes")

    def test_legacy_workspace_recorder_does_not_write_analysis_source_layout(self):
        result = self._make_result(
            "exp_source_legacy",
            before_source=self._source("before", "/runs/before"),
            after_source=self._source("after", "/runs/after"),
        )
        scenario = Scenario(model_name="unit")
        plan = Plan(
            id="plan_unit",
            candidates=(get_candidate("memory.copy_cast_cleanup"),),
            reason="unit",
            expected_gain=0.1,
            expected_risk=0.1,
            expected_cost=0.1,
        )
        experiment = Experiment(
            id=result.experiment_id,
            parent_state_id="root",
            plan=plan,
            scenario=scenario,
        )
        experiment.result = result
        state = OptimizationState(state_id="state", model_id="unit")
        state.register_experiment(experiment)
        with tempfile.TemporaryDirectory() as tmp:
            JsonExperimentRecorder(Path(tmp))(experiment, state)
            exp_dir = Path(tmp) / "experiments" / "exp_source_legacy"

            self.assertTrue((exp_dir / "result.json").exists())
            self.assertFalse((exp_dir / "before" / "analysis_source.json").exists())
            self.assertFalse((exp_dir / "after" / "analysis_source.json").exists())


class SessionTimelineTests(unittest.TestCase):
    """Tests for session-level timeline and summary recording."""

    def _make_session_paths(self, tmp: str) -> SessionPaths:
        return SessionPaths(
            root=Path(tmp) / "model_level_runs",
            model_slug="unit",
            scenario_slug="bs1_fp16_npu",
            session_id="session_001",
        )

    def _experiment(
        self,
        experiment_id: str,
        *,
        verdict: Verdict,
        correctness_pass: bool = True,
        after_value: float = 8.0,
        final_status: str = "kept",
    ) -> Experiment:
        scenario = Scenario(model_name="unit")
        candidate = get_candidate("memory.copy_cast_cleanup")
        plan = Plan(
            id=f"plan_{experiment_id}",
            candidates=(candidate,),
            reason="unit",
            expected_gain=0.1,
            expected_risk=0.1,
            expected_cost=0.1,
        )
        experiment = Experiment(
            id=experiment_id,
            parent_state_id="root",
            plan=plan,
            scenario=scenario,
        )
        failure_stage = None if correctness_pass else "verify"
        failure_scope = None if correctness_pass else "correctness"
        experiment.result = Result(
            experiment_id=experiment_id,
            candidate_ids=("memory.copy_cast_cleanup",),
            correctness_pass=correctness_pass,
            correctness_metrics={},
            before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", after_value, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics_valid=correctness_pass,
            failure_stage=failure_stage,
            failure_scope=failure_scope,
            verdict=verdict,
            verdict_reason=f"{verdict.value} reason",
            artifacts={
                "plan_handle": {
                    "plan_id": f"plan_{experiment_id}",
                    "handles": [
                        {
                            "action_id": "memory.copy_cast_cleanup",
                            "candidate_id": "memory.copy_cast_cleanup",
                            "status": "planned",
                            "final_status": final_status,
                            "artifacts": {"patch_snapshot_status": "skipped_non_patch_action"},
                        },
                    ],
                },
            },
        )
        return experiment

    def _record(self, recorder: JsonExperimentRecorder, experiment: Experiment, state: OptimizationState) -> None:
        state.register_experiment(experiment)
        recorder(experiment, state)

    def test_baseline_is_tracked_separately_from_experiment_timeline(self):
        scenario = Scenario(model_name="unit")
        baseline = Experiment(
            id="exp_baseline",
            parent_state_id="root",
            plan=Plan(id="baseline", candidates=(), reason="baseline", expected_gain=0.0, expected_risk=0.0, expected_cost=0.0),
            scenario=scenario,
        )
        state = OptimizationState(state_id="state", model_id="unit")
        with tempfile.TemporaryDirectory() as tmp:
            session_paths = self._make_session_paths(tmp)
            recorder = JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)
            recorder(baseline, state)
            timeline = json.loads(session_paths.timeline_json.read_text())

        self.assertEqual(timeline["baseline"]["experiment_id"], "exp_baseline")
        self.assertEqual(timeline["experiments"], [])

    def test_keep_move_on_and_revert_entries_are_recorded(self):
        state = OptimizationState(state_id="state", model_id="unit")
        with tempfile.TemporaryDirectory() as tmp:
            session_paths = self._make_session_paths(tmp)
            recorder = JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)
            self._record(recorder, self._experiment("exp_keep_timeline", verdict=Verdict.KEEP, after_value=8.0), state)
            self._record(
                recorder,
                self._experiment("exp_move_timeline", verdict=Verdict.MOVE_ON, after_value=9.9, final_status="reverted"),
                state,
            )
            self._record(
                recorder,
                self._experiment("exp_revert_timeline", verdict=Verdict.REVERT, correctness_pass=False, after_value=10.0, final_status="reverted"),
                state,
            )
            timeline = json.loads(session_paths.timeline_json.read_text())
            summary = session_paths.summary_md.read_text()

        entries = {entry["experiment_id"]: entry for entry in timeline["experiments"]}
        self.assertEqual(entries["exp_keep_timeline"]["verdict"], "keep")
        self.assertEqual(entries["exp_keep_timeline"]["measure_status"], "succeeded")
        self.assertEqual(entries["exp_keep_timeline"]["primary_metric"], "tpot_ms")
        self.assertEqual(entries["exp_keep_timeline"]["before_primary_value"], 10.0)
        self.assertEqual(entries["exp_keep_timeline"]["after_primary_value"], 8.0)
        self.assertEqual(entries["exp_move_timeline"]["verdict"], "move_on")
        self.assertEqual(entries["exp_revert_timeline"]["verdict"], "revert")
        self.assertFalse(entries["exp_revert_timeline"]["correctness_pass"])
        self.assertIn("exp_keep_timeline", summary)
        self.assertIn("memory.copy_cast_cleanup", summary)

    def test_timeline_upserts_duplicate_experiment_id(self):
        state = OptimizationState(state_id="state", model_id="unit")
        with tempfile.TemporaryDirectory() as tmp:
            session_paths = self._make_session_paths(tmp)
            recorder = JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)
            experiment = self._experiment("exp_duplicate", verdict=Verdict.MOVE_ON, after_value=9.9, final_status="reverted")
            self._record(recorder, experiment, state)
            experiment.result.verdict = Verdict.KEEP
            experiment.result.verdict_reason = "updated keep"
            experiment.result.after_metrics = {"tpot_ms": Metric("tpot_ms", 8.0, "ms", Direction.LOWER_IS_BETTER)}
            recorder(experiment, state)
            timeline = json.loads(session_paths.timeline_json.read_text())

        entries = [entry for entry in timeline["experiments"] if entry["experiment_id"] == "exp_duplicate"]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["verdict"], "keep")
        self.assertEqual(entries[0]["verdict_reason"], "updated keep")
        self.assertEqual(entries[0]["after_primary_value"], 8.0)

    def test_latest_pointer_tracks_latest_while_timeline_keeps_all_entries(self):
        state = OptimizationState(state_id="state", model_id="unit")
        with tempfile.TemporaryDirectory() as tmp:
            session_paths = self._make_session_paths(tmp)
            recorder = JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)
            self._record(recorder, self._experiment("exp_first", verdict=Verdict.KEEP, after_value=8.0), state)
            self._record(recorder, self._experiment("exp_second", verdict=Verdict.MOVE_ON, after_value=9.9, final_status="reverted"), state)
            timeline = json.loads(session_paths.timeline_json.read_text())
            latest = json.loads(session_paths.latest_experiment_json.read_text())

        self.assertEqual([entry["experiment_id"] for entry in timeline["experiments"]], ["exp_first", "exp_second"])
        self.assertEqual(latest["experiment_id"], "exp_second")
        self.assertEqual(latest["experiment_dir"], "experiments/exp_second_memory_copy_cast_cleanup")
        self.assertTrue(Path(latest["experiment_dir"]).is_relative_to(Path("experiments")))
        self.assertTrue(Path(latest["experiment_dir_abs"]).is_absolute())
        self.assertEqual(latest["result_json"], "experiments/exp_second_memory_copy_cast_cleanup/result.json")
        self.assertTrue(Path(latest["result_json_abs"]).is_absolute())
        self.assertEqual(latest["state_after_json"], "experiments/exp_second_memory_copy_cast_cleanup/state_after.json")
        self.assertTrue(Path(latest["state_after_json_abs"]).is_absolute())

    def test_patch_points_report_upserts_statuses_for_closed_loop_candidates(self):
        state = OptimizationState(state_id="state", model_id="unit")
        with tempfile.TemporaryDirectory() as tmp:
            session_paths = self._make_session_paths(tmp)
            recorder = JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)
            self._record(recorder, self._experiment("exp_keep", verdict=Verdict.KEEP, after_value=8.0), state)
            self._record(
                recorder,
                self._experiment("exp_move", verdict=Verdict.MOVE_ON, after_value=9.9, final_status="reverted"),
                state,
            )
            self._record(
                recorder,
                self._experiment("exp_blocked", verdict=Verdict.REVERT, correctness_pass=False, after_value=10.0, final_status="revert_failed"),
                state,
            )
            patch_points = session_paths.patch_points_md.read_text()

        self.assertEqual(patch_points.count("## memory.copy_cast_cleanup - copy_cast"), 3)
        self.assertIn("- Status: kept", patch_points)
        self.assertIn("- Status: reverted", patch_points)
        self.assertIn("- Status: blocked", patch_points)
        self.assertNotIn("- Status: move_on", patch_points)
        self.assertIn("experiments/exp_keep_memory_copy_cast_cleanup/result.json", patch_points)
        self.assertIn("- Forbidden locations: run_dir, before_run_dir, after_run_dir, model_source, fixed harness files, root AutoKernel scripts", patch_points)

    def test_patch_points_report_records_planned_and_not_implemented_candidates(self):
        scenario = Scenario(model_name="unit")
        state = OptimizationState(state_id="state", model_id="unit")
        planned_experiment = self._experiment("exp_planned", verdict=Verdict.KEEP, after_value=8.0)
        planned_experiment.result = None

        candidate = get_candidate("memory.layout_cleanup")
        not_impl_experiment = Experiment(
            id="exp_not_impl",
            parent_state_id="root",
            plan=Plan(
                id="plan_not_impl",
                candidates=(candidate,),
                reason="choose memory.layout_cleanup: target=layout_transform",
                expected_gain=0.05,
                expected_risk=0.15,
                expected_cost=0.25,
            ),
            scenario=scenario,
        )
        not_impl_experiment.result = Result(
            experiment_id="exp_not_impl",
            candidate_ids=("memory.layout_cleanup",),
            correctness_pass=False,
            correctness_metrics={},
            before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics_valid=False,
            error="Action memory.layout_cleanup is registered but not implemented yet",
            failure_stage="apply",
            failure_scope="infrastructure",
            retryable=True,
            verdict=Verdict.REVERT,
            verdict_reason="Action memory.layout_cleanup is registered but not implemented yet",
        )

        with tempfile.TemporaryDirectory() as tmp:
            session_paths = self._make_session_paths(tmp)
            recorder = JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)
            self._record(recorder, planned_experiment, state)
            self._record(recorder, not_impl_experiment, state)
            patch_points = session_paths.patch_points_md.read_text()

        self.assertIn("## memory.copy_cast_cleanup - copy_cast", patch_points)
        self.assertIn("- Status: planned", patch_points)
        self.assertIn("## memory.layout_cleanup - layout_cleanup", patch_points)
        self.assertIn("- Status: not_implemented", patch_points)
        self.assertIn("ActionDispatcher", patch_points)

    def test_legacy_workspace_recorder_does_not_write_timeline_or_summary(self):
        state = OptimizationState(state_id="state", model_id="unit")
        experiment = self._experiment("exp_legacy_timeline", verdict=Verdict.KEEP, after_value=8.0)
        state.register_experiment(experiment)
        with tempfile.TemporaryDirectory() as tmp:
            JsonExperimentRecorder(Path(tmp))(experiment, state)

            self.assertFalse((Path(tmp) / "reports" / "timeline.json").exists())
            self.assertFalse((Path(tmp) / "reports" / "summary.md").exists())


class OptimizationPointAndPathPlannerTests(unittest.TestCase):
    def _make_session_paths(self, tmp: str) -> SessionPaths:
        return SessionPaths(
            root=Path(tmp) / "model_level_runs",
            model_slug="unit",
            scenario_slug="bs1_fp16_npu",
            session_id="session_points",
        )

    def _record_patch_experiment(
        self,
        tmp: str,
        session_paths: SessionPaths,
        state: OptimizationState,
        *,
        candidate_id: str = "memory.copy_cast_cleanup",
        experiment_id: str = "exp_memory",
        target_file: str = "model.py",
        before_line: str = "x = tensor.to('npu')",
        after_line: str = "x = tensor",
        before_value: float = 10.0,
        after_value: float = 8.0,
        verdict: Verdict = Verdict.KEEP,
    ) -> dict:
        scenario = Scenario(model_name="unit")
        candidate = get_candidate(candidate_id)
        repo = Path(tmp) / f"repo_{experiment_id}"
        repo.mkdir()
        (repo / target_file).write_text(before_line + "\n", encoding="utf-8")
        patch = Path(tmp) / f"{experiment_id}.patch"
        patch.write_text(
            f"diff --git a/{target_file} b/{target_file}\n"
            f"--- a/{target_file}\n"
            f"+++ b/{target_file}\n"
            "@@ -1 +1 @@\n"
            f"-{before_line}\n"
            f"+{after_line}\n",
            encoding="utf-8",
        )
        dispatcher = ActionDispatcher()
        context = ActionContext(
            repo_dir=repo,
            workspace=session_paths.session_dir,
            metadata={"patches": {candidate_id: str(patch)}},
        )
        plan = Plan(
            id=f"plan_{experiment_id}",
            candidates=(candidate,),
            reason=f"choose {candidate_id}",
            expected_gain=0.1,
            expected_risk=candidate.risk,
            expected_cost=candidate.cost,
        )
        handle = dispatcher.apply_plan(plan, context, dry_run=False).mark_final_status("kept")
        experiment = Experiment(
            id=experiment_id,
            parent_state_id="root",
            plan=plan,
            scenario=scenario,
        )
        experiment.result = Result(
            experiment_id=experiment_id,
            candidate_ids=(candidate_id,),
            correctness_pass=True,
            correctness_metrics={"cosine": Metric("cosine", 1.0, "", Direction.HIGHER_IS_BETTER)},
            before_metrics={"tpot_ms": Metric("tpot_ms", before_value, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", after_value, "ms", Direction.LOWER_IS_BETTER)},
            verdict=verdict,
            verdict_reason="unit point",
            artifacts={
                "plan_handle": handle,
                "primary_metric": "tpot_ms",
                "verification_command": "python verify.py --unit",
            },
        )
        state.register_experiment(experiment)
        JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)(experiment, state)
        latest = json.loads(session_paths.latest_experiment_json.read_text(encoding="utf-8"))
        exp_dir = session_paths.session_dir / latest["experiment_dir"]
        return json.loads((exp_dir / "optimization_point.json").read_text(encoding="utf-8"))

    def test_session_recorder_writes_optimization_point_and_pool_from_patch_evidence(self):
        state = OptimizationState(state_id="state", model_id="unit")
        with tempfile.TemporaryDirectory() as tmp:
            session_paths = self._make_session_paths(tmp)
            point = self._record_patch_experiment(tmp, session_paths, state)
            report = json.loads((session_paths.reports_dir / "optimization_points.json").read_text(encoding="utf-8"))

        self.assertEqual(point["status"], "eligible")
        self.assertEqual(point["candidate_id"], "memory.copy_cast_cleanup")
        self.assertEqual(point["action_id"], "memory.copy_cast_cleanup")
        self.assertEqual(point["family"], "copy_cast_cleanup")
        self.assertEqual(point["patch_file"], "experiments/exp_memory_memory_copy_cast_cleanup/apply/actions/memory_copy_cast_cleanup/patch.patch")
        self.assertEqual(point["modified_files"], ["model.py"])
        self.assertEqual(point["correctness"]["pass"], True)
        self.assertAlmostEqual(point["improvement"]["primary_improvement"], 0.2)
        self.assertEqual(point["replay"]["artifacts"]["patch_manifest"], "experiments/exp_memory_memory_copy_cast_cleanup/apply/actions/memory_copy_cast_cleanup/patch_manifest.json")
        self.assertEqual(report["summary"]["eligible"], 1)
        self.assertEqual(report["eligible_points"][0]["point_id"], point["point_id"])

    def test_optimization_point_marks_failed_or_missing_patch_experiment_ineligible(self):
        scenario = Scenario(model_name="unit")
        state = OptimizationState(state_id="state", model_id="unit")
        candidate = get_candidate("memory.copy_cast_cleanup")
        experiment = Experiment(
            id="exp_failed",
            parent_state_id="root",
            plan=Plan(
                id="plan_failed",
                candidates=(candidate,),
                reason="unit failed",
                expected_gain=0.1,
                expected_risk=0.1,
                expected_cost=0.1,
            ),
            scenario=scenario,
        )
        experiment.result = Result(
            experiment_id="exp_failed",
            candidate_ids=("memory.copy_cast_cleanup",),
            correctness_pass=False,
            correctness_metrics={},
            before_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics={"tpot_ms": Metric("tpot_ms", 10.0, "ms", Direction.LOWER_IS_BETTER)},
            after_metrics_valid=False,
            failure_stage="verify",
            verdict=Verdict.REVERT,
            artifacts={"primary_metric": "tpot_ms"},
        )
        state.register_experiment(experiment)
        with tempfile.TemporaryDirectory() as tmp:
            session_paths = self._make_session_paths(tmp)
            JsonExperimentRecorder(Path(tmp) / "unused", session_paths=session_paths)(experiment, state)
            exp_dir = session_paths.experiments_dir / "exp_failed_memory_copy_cast_cleanup"
            point = json.loads((exp_dir / "optimization_point.json").read_text(encoding="utf-8"))
            report = json.loads((session_paths.reports_dir / "optimization_points.json").read_text(encoding="utf-8"))

        self.assertEqual(point["status"], "ineligible")
        self.assertEqual(point["ineligible_reason"], "failure_stage:verify")
        self.assertEqual(report["summary"]["eligible"], 0)
        self.assertEqual(report["summary"]["ineligible"], 1)

    def test_path_planner_generates_read_only_paths_and_filters_conflicts(self):
        scenario = Scenario(model_name="unit").to_dict()

        def point(
            candidate_id: str,
            family: str,
            modified_files: tuple[str, ...],
            improvement: float,
            *,
            dependencies: tuple[str, ...] = (),
            conflicts: tuple[str, ...] = (),
        ) -> OptimizationPoint:
            return optimization_point_from_dict({
                "schema_version": 1,
                "point_id": f"point_{candidate_id.replace('.', '_')}",
                "experiment_id": f"exp_{candidate_id.replace('.', '_')}",
                "candidate_id": candidate_id,
                "action_id": candidate_id,
                "family": family,
                "phase": "unit",
                "status": "eligible",
                "verdict": "keep",
                "patch_file": f"experiments/{candidate_id}/patch.patch",
                "patch_sha256": f"{candidate_id}-sha",
                "modified_files": list(modified_files),
                "touched_targets": list(modified_files),
                "scenario": scenario,
                "correctness": {"pass": True},
                "before_metrics": {"tpot_ms": {"value": 10.0, "direction": "lower_is_better"}},
                "after_metrics": {"tpot_ms": {"value": 9.0, "direction": "lower_is_better"}},
                "improvement": {"primary_metric": "tpot_ms", "primary_improvement": improvement},
                "composition": {
                    "dependencies": list(dependencies),
                    "conflicts": list(conflicts),
                    "unlocks": [],
                    "risk": 0.1,
                    "cost": 0.1,
                    "eligible": True,
                    "ineligible_reason": None,
                },
                "replay": {"apply_command": "git apply patch.patch", "artifacts": {}},
            })

        memory = point("memory.copy_cast_cleanup", "memory", ("model.py",), 0.20)
        attention = point("attention.mask_cache", "attention", ("attention.py",), 0.12)
        graph = point("graph.torch_compile", "graph", ("graph.py",), 0.25, conflicts=("attention.mask_cache",))
        duplicate_file = point("operator.fused_rmsnorm", "operator", ("model.py",), 0.18)
        paths = plan_paths(
            (memory, attention, graph, duplicate_file),
            config=PathPlannerConfig(max_path_len=2, beam_width=5),
        )

        path_sets = {tuple(path.candidate_ids) for path in paths}
        self.assertIn(("memory.copy_cast_cleanup", "attention.mask_cache"), path_sets)
        self.assertNotIn(("attention.mask_cache", "graph.torch_compile"), path_sets)
        self.assertNotIn(("memory.copy_cast_cleanup", "operator.fused_rmsnorm"), path_sets)
        self.assertTrue(any(rejected["reason"] == "candidate_conflict" for path in paths for rejected in path.rejected))
        self.assertTrue(any(rejected["reason"] == "modified_file_overlap" for path in paths for rejected in path.rejected))

    def test_path_planner_reads_points_report_and_writes_candidates(self):
        state = OptimizationState(state_id="state", model_id="unit")
        with tempfile.TemporaryDirectory() as tmp:
            session_paths = self._make_session_paths(tmp)
            self._record_patch_experiment(
                tmp,
                session_paths,
                state,
                candidate_id="memory.copy_cast_cleanup",
                experiment_id="exp_memory",
                target_file="model.py",
                before_line="x = tensor.to('npu')",
                after_line="x = tensor",
                after_value=8.0,
            )
            self._record_patch_experiment(
                tmp,
                session_paths,
                state,
                candidate_id="attention.mask_cache",
                experiment_id="exp_attention",
                target_file="attention.py",
                before_line="mask = build_attention_mask(seq_len)",
                after_line="mask = get_cached_attention_mask(seq_len)",
                after_value=8.8,
            )
            report_path = session_paths.reports_dir / "optimization_points.json"
            points = load_optimization_points_report(report_path)
            candidates_path = session_paths.reports_dir / "path_candidates.json"
            paths = plan_paths_from_report(
                report_path,
                output_path=candidates_path,
                config=PathPlannerConfig(max_path_len=2, beam_width=3),
            )
            payload = json.loads(candidates_path.read_text(encoding="utf-8"))

        self.assertEqual(len(points), 2)
        self.assertTrue(all(point.eligible for point in points))
        self.assertTrue(paths)
        self.assertIn(
            {"memory.copy_cast_cleanup", "attention.mask_cache"},
            [set(path.candidate_ids) for path in paths],
        )
        self.assertEqual(payload["schema_version"], 1)
        self.assertIn("heuristic ordering only", payload["planner"]["scoring"])
        self.assertEqual(payload["summary"]["eligible_points"], 2)

    def test_path_runner_replays_path_and_writes_best_path_from_real_measurement(self):
        state = OptimizationState(state_id="state", model_id="unit")
        with tempfile.TemporaryDirectory() as tmp:
            session_paths = self._make_session_paths(tmp)
            self._record_patch_experiment(
                tmp,
                session_paths,
                state,
                candidate_id="memory.copy_cast_cleanup",
                experiment_id="exp_memory",
                target_file="model.py",
                before_line="x = tensor.to('npu')",
                after_line="x = tensor",
                after_value=8.0,
            )
            self._record_patch_experiment(
                tmp,
                session_paths,
                state,
                candidate_id="attention.mask_cache",
                experiment_id="exp_attention",
                target_file="attention.py",
                before_line="mask = build_attention_mask(seq_len)",
                after_line="mask = get_cached_attention_mask(seq_len)",
                after_value=8.8,
            )
            patch_repo = Path(tmp) / "path_repo"
            patch_repo.mkdir()
            (patch_repo / "model.py").write_text("x = tensor.to('npu')\n", encoding="utf-8")
            (patch_repo / "attention.py").write_text("mask = build_attention_mask(seq_len)\n", encoding="utf-8")

            points_report = session_paths.reports_dir / "optimization_points.json"
            candidates_path = session_paths.reports_dir / "path_candidates.json"
            plan_paths_from_report(
                points_report,
                output_path=candidates_path,
                config=PathPlannerConfig(max_path_len=2, beam_width=3),
            )
            verify_calls = []

            def verify_fn(path, point):
                verify_calls.append(point.candidate_id)
                return True, {"cosine": 1.0}

            def measure_fn(path, points):
                self.assertEqual(set(point.candidate_id for point in points), {"memory.copy_cast_cleanup", "attention.mask_cache"})
                return {"tpot_ms": {"value": 7.0, "direction": "lower_is_better", "unit": "ms"}}

            results = run_path_candidates(
                path_candidates_json=candidates_path,
                optimization_points_json=points_report,
                patch_repo=patch_repo,
                workspace=session_paths.session_dir,
                verify_fn=verify_fn,
                measure_fn=measure_fn,
                config=PathRunnerConfig(primary_metric="tpot_ms", min_gain=0.01),
                max_paths=1,
            )
            best = json.loads((session_paths.reports_dir / "best_path.json").read_text(encoding="utf-8"))
            summary = (session_paths.reports_dir / "path_summary.md").read_text(encoding="utf-8")
            result_path = session_paths.session_dir / "path_experiments" / results[0].path_id / "result.json"
            result_exists = result_path.exists()

            self.assertEqual((patch_repo / "model.py").read_text(encoding="utf-8"), "x = tensor.to('npu')\n")
            self.assertEqual((patch_repo / "attention.py").read_text(encoding="utf-8"), "mask = build_attention_mask(seq_len)\n")

        self.assertTrue(results)
        self.assertEqual(results[0].final_verdict, "keep")
        self.assertEqual(results[0].status, "verified")
        self.assertAlmostEqual(results[0].primary_improvement, 0.3)
        self.assertEqual(set(verify_calls), {"memory.copy_cast_cleanup", "attention.mask_cache"})
        self.assertTrue(result_exists)
        self.assertEqual(best["best_path"]["path_id"], results[0].path_id)
        self.assertEqual(best["best_path"]["primary_improvement"], results[0].primary_improvement)
        self.assertIn(results[0].path_id, summary)

    def test_path_runner_stops_on_correctness_failure_and_reverts(self):
        state = OptimizationState(state_id="state", model_id="unit")
        with tempfile.TemporaryDirectory() as tmp:
            session_paths = self._make_session_paths(tmp)
            self._record_patch_experiment(
                tmp,
                session_paths,
                state,
                candidate_id="memory.copy_cast_cleanup",
                experiment_id="exp_memory",
                target_file="model.py",
                before_line="x = tensor.to('npu')",
                after_line="x = tensor",
                after_value=8.0,
            )
            patch_repo = Path(tmp) / "path_repo"
            patch_repo.mkdir()
            (patch_repo / "model.py").write_text("x = tensor.to('npu')\n", encoding="utf-8")

            points_report = session_paths.reports_dir / "optimization_points.json"
            candidates_path = session_paths.reports_dir / "path_candidates.json"
            plan_paths_from_report(
                points_report,
                output_path=candidates_path,
                config=PathPlannerConfig(max_path_len=1, beam_width=1),
            )

            results = run_path_candidates(
                path_candidates_json=candidates_path,
                optimization_points_json=points_report,
                patch_repo=patch_repo,
                workspace=session_paths.session_dir,
                verify_fn=lambda path, point: (False, {"cosine": 0.1}),
                measure_fn=lambda path, points: self.fail("measure_fn should not run after correctness failure"),
                config=PathRunnerConfig(primary_metric="tpot_ms", min_gain=0.01),
            )
            best = json.loads((session_paths.reports_dir / "best_path.json").read_text(encoding="utf-8"))

            self.assertEqual((patch_repo / "model.py").read_text(encoding="utf-8"), "x = tensor.to('npu')\n")

        self.assertEqual(results[0].final_verdict, "revert")
        self.assertEqual(results[0].failure_stage, "verify")
        self.assertEqual(results[0].steps[0].verify_pass, False)
        self.assertIsNone(best["best_path"])


if __name__ == "__main__":
    unittest.main()
