# system/utils/excel_logger.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import json
from datetime import datetime  # ✅ 新增

from openpyxl import Workbook, load_workbook
from openpyxl.worksheet.worksheet import Worksheet


_HEADERS = [
    "Averaged Train Loss",
    "Averaged Test Accuracy",
    "Averaged Test AUC",
    "Std Test Accuracy",
    "Std Test AUC",
]


def _safe_str(x) -> str:
    s = str(x)
    for ch in ['\\', '/', ':', '*', '?', '"', '<', '>', '|']:
        s = s.replace(ch, "_")
    return s


def _find_dataset_config_path(repo_root: Path, dataset_name: str) -> Optional[Path]:
    dataset_root = repo_root / "dataset"
    if not dataset_root.exists():
        return None

    p = dataset_root / dataset_name / "config.json"
    if p.exists():
        return p

    target = dataset_name.lower()
    for child in dataset_root.iterdir():
        if child.is_dir() and child.name.lower() == target:
            p2 = child / "config.json"
            if p2.exists():
                return p2

    return None


def _get_dir_value(args) -> str:
    if hasattr(args, "dir") and getattr(args, "dir") is not None:
        return _safe_str(getattr(args, "dir"))
    if hasattr(args, "alpha") and getattr(args, "alpha") is not None:
        return _safe_str(getattr(args, "alpha"))

    try:
        repo_root = Path(__file__).resolve().parents[2]
        dataset_name = str(getattr(args, "dataset", "")).strip()
        if not dataset_name:
            return "NA"

        cfg_path = _find_dataset_config_path(repo_root, dataset_name)
        if cfg_path is None:
            return "NA"

        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)

        if "alpha" in cfg:
            return _safe_str(cfg["alpha"])
        if "dir" in cfg:
            return _safe_str(cfg["dir"])
    except Exception:
        pass

    return "NA"


def build_results_xlsx_path(args) -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    algorithm = _safe_str(getattr(args, "algorithm", "UnknownAlgo"))
    dataset = _safe_str(getattr(args, "dataset", "UnknownData"))
    dir_val = _get_dir_value(args)
    num_clients = _safe_str(getattr(args, "num_clients", "NA"))

    # ✅ 新增时间戳：精确到秒，避免覆盖
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = f"{algorithm}_{dataset}_dir{dir_val}_nc{num_clients}_{ts}.xlsx"
    return results_dir / filename


@dataclass
class ExcelRoundLogger:
    args: object
    run_id: int = 0
    sheet_prefix: str = "run"

    def __post_init__(self):
        self.path: Path = build_results_xlsx_path(self.args)
        self.sheet_name: str = f"{self.sheet_prefix}_{self.run_id}"

    def _get_or_create_ws(self, wb) -> Worksheet:
        if self.sheet_name in wb.sheetnames:
            ws = wb[self.sheet_name]
        else:
            ws = wb.create_sheet(self.sheet_name)
            for col, name in enumerate(_HEADERS, start=1):
                ws.cell(row=1, column=col, value=name)
            ws.freeze_panes = "A2"
        for col, name in enumerate(_HEADERS, start=1):
            if ws.cell(row=1, column=col).value != name:
                ws.cell(row=1, column=col, value=name)
        return ws

    def log(
        self,
        round_idx: int,
        avg_train_loss: Optional[float],
        avg_test_acc: Optional[float],
        avg_test_auc: Optional[float],
        std_test_acc: Optional[float],
        std_test_auc: Optional[float],
    ) -> None:
        if self.path.exists():
            wb = load_workbook(self.path)
        else:
            wb = Workbook()
            if "Sheet" in wb.sheetnames and len(wb.sheetnames) == 1:
                ws0 = wb["Sheet"]
                wb.remove(ws0)

        ws = self._get_or_create_ws(wb)

        row = int(round_idx) + 2
        values = [avg_train_loss, avg_test_acc, avg_test_auc, std_test_acc, std_test_auc]
        for col, v in enumerate(values, start=1):
            ws.cell(row=row, column=col, value=None if v is None else float(v))

        wb.save(self.path)
