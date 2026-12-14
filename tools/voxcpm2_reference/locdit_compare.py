"""离线比较 LocDiT 中间输入输出（基于统一 Layer 1/2 ORT 与 FlowDiTStage）；不进入发行 wheel。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from streamvox.backends.device import ExecutionTarget, select_onnx_backend
from streamvox.backends.ort.graph_runner import OrtGraphRunner
from streamvox.backends.ort.session import OrtSessionConfig
from streamvox.stages.flow_dit import FlowDiTStage


@dataclass(frozen=True)
class LocDiTOrtCompareResult:
    """描述一次 M4 ORT 对拍结果。"""

    locdit_onnx_path: str
    lm_to_dit_proj_onnx_path: str
    res_to_dit_proj_onnx_path: str
    case_dir: str
    providers: list[str]
    dit_hidden: dict[str, float]
    curr_patch: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        """转为 JSON 友好的字典。"""
        return asdict(self)


def _create_ort_runner(onnx_path: str | Path, *, prefer_gpu: bool) -> OrtGraphRunner:
    """按统一 ORT 会话工厂创建推理执行器。"""
    target = ExecutionTarget(family="onnx", mode="auto" if prefer_gpu else "cpu")
    resolution = select_onnx_backend(target=target, model_label="voxcpm2-reference")
    config = OrtSessionConfig(
        backend=resolution.backend,
        device_id=0 if resolution.device_index is None else resolution.device_index,
        use_tf32=False,
    )
    return OrtGraphRunner(Path(onnx_path), config)


def compare_locdit_ort_against_case(
    *,
    locdit_onnx_path: str,
    lm_to_dit_proj_onnx_path: str,
    res_to_dit_proj_onnx_path: str,
    case_dir: str,
    prefer_gpu: bool = True,
) -> LocDiTOrtCompareResult:
    """用 M0 case 对拍 ``lm_to_dit_proj + res_to_dit_proj + LocDiT + CFM`` 的 ORT 输出。"""
    case_root = Path(case_dir).resolve()
    manifest = json.loads((case_root / "manifest.json").read_text(encoding="utf-8"))
    cfg_value = float(manifest["case"]["cfg_value"])

    lm_hidden = _load_case_tensor(case_root, "lm_hidden")[None, ...]
    residual_hidden = _load_case_tensor(case_root, "residual_hidden")[None, ...]
    expected_dit_hidden = _load_case_tensor(case_root, "dit_hidden")
    dit_noise = _load_case_tensor(case_root, "dit_noise")[None, ...]
    dit_t_span = _load_case_tensor(case_root, "dit_t_span")
    dit_cond = _load_case_tensor(case_root, "dit_cond")[None, ...]
    expected_curr_patch = _load_case_tensor(case_root, "curr_patch")

    lm_proj_runner = _create_ort_runner(lm_to_dit_proj_onnx_path, prefer_gpu=prefer_gpu)
    res_proj_runner = _create_ort_runner(res_to_dit_proj_onnx_path, prefer_gpu=prefer_gpu)
    locdit_runner = _create_ort_runner(locdit_onnx_path, prefer_gpu=prefer_gpu)
    stage = FlowDiTStage(
        stage_id="locdit",
        estimator_path=Path(locdit_onnx_path),
        base_runner=locdit_runner,
    )
    try:
        dit_hidden_lm = np.asarray(next(iter(lm_proj_runner.run({"lm_hidden": lm_hidden}).values())), dtype=np.float32)
        dit_hidden_res = np.asarray(
            next(iter(res_proj_runner.run({"residual_hidden": residual_hidden}).values())),
            dtype=np.float32,
        )
        dit_hidden = np.concatenate([dit_hidden_lm, dit_hidden_res], axis=-1)
        timesteps = max(1, int(dit_t_span.size) - 1)
        solved = stage.solve_patch(
            mu=dit_hidden,
            cond=dit_cond,
            timesteps=timesteps,
            cfg_value=cfg_value,
            use_cfg_zero_star=True,
            rng=np.random.default_rng(0),
            noise=dit_noise,
        )
        curr_patch = solved.squeeze(0).transpose(1, 0)
        return LocDiTOrtCompareResult(
            locdit_onnx_path=str(Path(locdit_onnx_path).resolve()),
            lm_to_dit_proj_onnx_path=str(Path(lm_to_dit_proj_onnx_path).resolve()),
            res_to_dit_proj_onnx_path=str(Path(res_to_dit_proj_onnx_path).resolve()),
            case_dir=str(case_root),
            providers=list(lm_proj_runner.providers),
            dit_hidden=_compare_array(dit_hidden.squeeze(0), expected_dit_hidden),
            curr_patch=_compare_array(curr_patch, expected_curr_patch),
        )
    finally:
        stage.close()
        lm_proj_runner.close()
        res_proj_runner.close()


def write_locdit_ort_compare(
    *,
    locdit_onnx_path: str,
    lm_to_dit_proj_onnx_path: str,
    res_to_dit_proj_onnx_path: str,
    case_dir: str,
    output_path: str,
    prefer_gpu: bool = True,
) -> LocDiTOrtCompareResult:
    """执行对拍并写出 JSON 报告。"""
    result = compare_locdit_ort_against_case(
        locdit_onnx_path=locdit_onnx_path,
        lm_to_dit_proj_onnx_path=lm_to_dit_proj_onnx_path,
        res_to_dit_proj_onnx_path=res_to_dit_proj_onnx_path,
        case_dir=case_dir,
        prefer_gpu=prefer_gpu,
    )
    output_file = Path(output_path).resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _load_case_tensor(case_dir: Path, tensor_name: str) -> np.ndarray:
    """读取单个 case 张量。"""
    tensor_path = case_dir / f"{tensor_name}.npy"
    if not tensor_path.exists():
        raise FileNotFoundError(f"missing tensor file: {tensor_path}")
    return np.load(tensor_path).astype(np.float32)


def _compare_array(actual: np.ndarray, expected: np.ndarray) -> dict[str, float]:
    """计算数值误差指标。"""
    actual_arr = np.asarray(actual, dtype=np.float32)
    expected_arr = np.asarray(expected, dtype=np.float32)
    abs_diff = np.abs(actual_arr - expected_arr)
    return {
        "max_abs_diff": float(abs_diff.max(initial=0.0)),
        "mean_abs_diff": float(abs_diff.mean()) if abs_diff.size else 0.0,
    }
