from __future__ import annotations

import json
import math
import tempfile
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable

from ._models import (
    EdgeClosure,
    HistoryEventRecord,
    ProgressEvent,
    PortArrivalDay,
    PortArrivalRecord,
    PortArrivalsReport,
    PortDisruption,
    RunConfig,
    RunResult,
    ShipHistoryRecord,
    ShipHistoryReport,
    ShipTypeConfig,
    StuckShipRecord,
)
from ._native import invoke_native
from ._resources import (
    DEFAULT_PRESET,
    available_presets,
    default_cache_dir,
    load_preset_payload,
    resolve_resource_path,
)


def default_config() -> RunConfig:
    return RunConfig(
        network_file="data/network.txt",
        legend_file="data/legend_markov_unified.csv",
        ship_type_configs=[
            ShipTypeConfig("GeneralCargo", 7127, "data/markov_2step_GeneralCargo.csv", 7.71),
            ShipTypeConfig("Container", 6231, "data/markov_2step_Container.csv", 11.47),
            ShipTypeConfig("RoRo", 1263, "data/markov_2step_RoRo.csv", 13.30),
            ShipTypeConfig("DryBulk", 10303, "data/markov_2step_DryBulk.csv", 7.88),
            ShipTypeConfig("Tanker", 11030, "data/markov_2step_Tanker.csv", 7.50),
        ],
        verbose=False,
        debug_logging=False,
        use_port_queues=True,
        use_pass_queues=False,
        port_arrival_count_mode="service_start",
        closures=[],
        port_disruptions=[],
        service_time_shape_k=1.0,
        idle_time_shape_k=1.0,
    )


def load_preset(name: str = DEFAULT_PRESET) -> RunConfig:
    payload = load_preset_payload(name)
    if "network_scaling_factor" in payload:
        raise ValueError(
            f"Preset '{name}' uses removed network_scaling_factor; define speed_knots per ship type."
        )
    return RunConfig(
        seed=1,
        endtime=float(payload.get("endtime", 100.0)),
        network_file=payload.get("network_file"),
        legend_file=payload.get("legend_file"),
        ship_type_configs=[
            ShipTypeConfig(
                name=item["name"],
                count=int(item["count"]),
                markov_file=item.get("markov_file"),
                speed_knots=_require_speed(item.get("speed_knots"), item["name"]),
            )
            for item in payload.get("ship_type_configs", [])
        ],
        verbose=bool(payload.get("verbose", False)),
        debug_logging=bool(payload.get("debug_logging", False)),
        profile_markov_loading=bool(payload.get("profile_markov_loading", False)),
        markov_cache_logging=bool(payload.get("markov_cache_logging", False)),
        markov_binary_cache=bool(payload.get("markov_binary_cache", True)),
        service_time_shape_k=float(payload.get("service_time_shape_k", 1.0)),
        idle_time_shape_k=float(payload.get("idle_time_shape_k", 1.0)),
        use_port_queues=bool(payload.get("use_port_queues", False)),
        use_pass_queues=bool(payload.get("use_pass_queues", False)),
        suez_daily_capacity=payload.get("suez_daily_capacity", 0),
        resample_unreachable_destination=bool(
            payload.get("resample_unreachable_destination", False)
        ),
        port_arrival_count_mode=payload.get("port_arrival_count_mode", "service_start"),
        final_ship_history_cutoff_time=payload.get("final_ship_history_cutoff_time"),
        closures=[
            EdgeClosure(
                edge_name=item["edge_name"],
                time_of_disruption=float(item["time_of_disruption"]),
                length_of_disruption=float(item["length_of_disruption"]),
                new_capacity=int(item["new_capacity"]),
                predictability=item.get("predictability"),
            )
            for item in payload.get("closures", [])
        ],
        port_disruptions=[
            PortDisruption(
                port_name=item["port_name"],
                time_of_disruption=float(item["time_of_disruption"]),
                length_of_disruption=float(item["length_of_disruption"]),
                sampling_percentage=float(item["sampling_percentage"]),
                delta_port_service_change=int(item["delta_port_service_change"]),
            )
            for item in payload.get("port_disruptions", [])
        ],
    )


def _require_speed(speed: object, ship_type: str) -> float:
    if speed is None:
        raise ValueError(f"Ship type '{ship_type}' is missing required speed_knots.")
    if isinstance(speed, bool) or not isinstance(speed, (int, float)):
        raise ValueError(
            f"Ship type '{ship_type}' speed_knots must be a positive finite number."
        )
    try:
        value = float(speed)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Ship type '{ship_type}' speed_knots must be a positive finite number.") from error
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"Ship type '{ship_type}' speed_knots must be a positive finite number."
        )
    return value


def _with_defaults(config: RunConfig) -> RunConfig:
    defaults = default_config()
    return RunConfig(
        seed=config.seed,
        endtime=config.endtime,
        network_file=config.network_file or defaults.network_file,
        legend_file=config.legend_file or defaults.legend_file,
        ship_type_configs=config.ship_type_configs or defaults.ship_type_configs,
        verbose=config.verbose,
        debug_logging=config.debug_logging,
        profile_markov_loading=config.profile_markov_loading,
        markov_cache_logging=config.markov_cache_logging,
        markov_binary_cache=config.markov_binary_cache,
        markov_cache_dir=config.markov_cache_dir,
        service_time_shape_k=config.service_time_shape_k,
        idle_time_shape_k=config.idle_time_shape_k,
        use_port_queues=config.use_port_queues,
        use_pass_queues=config.use_pass_queues,
        suez_daily_capacity=config.suez_daily_capacity,
        resample_unreachable_destination=config.resample_unreachable_destination,
        port_arrival_count_mode=config.port_arrival_count_mode,
        final_ship_history_cutoff_time=config.final_ship_history_cutoff_time,
        closures=config.closures,
        port_disruptions=config.port_disruptions,
        closure_duration=config.closure_duration,
        chokepoints=list(config.chokepoints),
        chokepoint_durations=list(config.chokepoint_durations),
        chokepoint_knowledge_levels=list(config.chokepoint_knowledge_levels),
        closure_start=config.closure_start,
        warm_start_path=config.warm_start_path,
        show_progress=config.show_progress,
        suppress_native_output=config.suppress_native_output,
    )


def _serialize_params(config: RunConfig, stack: ExitStack, report: str) -> dict:
    resolved = _with_defaults(config)
    port_mode = report == "port"
    return {
        "network_file": resolve_resource_path(resolved.network_file or "", stack),
        "legend_file": resolve_resource_path(resolved.legend_file or "", stack),
        "ship_type_configs": [
            {
                "name": item.name,
                "count": item.count,
                "markov_file": resolve_resource_path(item.markov_file or "", stack),
                "speed_knots": _require_speed(item.speed_knots, item.name),
            }
            for item in resolved.ship_type_configs
        ],
        "verbose": resolved.verbose,
        "debug_logging": resolved.debug_logging,
        "profile_markov_loading": resolved.profile_markov_loading,
        "markov_cache_logging": resolved.markov_cache_logging,
        "markov_binary_cache": resolved.markov_binary_cache,
        "markov_cache_dir": resolved.markov_cache_dir or str(default_cache_dir()),
        "service_time_shape_k": resolved.service_time_shape_k,
        "idle_time_shape_k": resolved.idle_time_shape_k,
        "use_port_queues": resolved.use_port_queues,
        "use_pass_queues": resolved.use_pass_queues,
        "suez_daily_capacity": resolved.suez_daily_capacity,
        "resample_unreachable_destination": resolved.resample_unreachable_destination,
        "port_arrival_count_mode": resolved.port_arrival_count_mode,
        "port_mode": port_mode,
        "show_progress": resolved.show_progress,
        "final_ship_history_cutoff_time": resolved.final_ship_history_cutoff_time
        or 0.0,
        "closures": [
            {
                "edge_name": item.edge_name,
                "time_of_disruption": item.time_of_disruption,
                "length_of_disruption": item.length_of_disruption,
                "new_capacity": item.new_capacity,
                **(
                    {"predictability": item.predictability}
                    if item.predictability
                    else {}
                ),
            }
            for item in resolved.closures
        ],
        "port_disruptions": [
            {
                "port_name": item.port_name,
                "time_of_disruption": item.time_of_disruption,
                "length_of_disruption": item.length_of_disruption,
                "sampling_percentage": item.sampling_percentage,
                "delta_port_service_change": item.delta_port_service_change,
            }
            for item in resolved.port_disruptions
        ],
    }


def _result_from_payload(payload: dict) -> RunResult:
    ship_report = None
    if payload.get("ship_report"):
        ship_report = ShipHistoryReport(
            cutoff_time=payload["ship_report"].get("cutoff_time") or 0.0,
            ships=[
                ShipHistoryRecord(
                    ship_id=item["ship_id"],
                    ship_type=item["ship_type"],
                    final_location=item["final_location"],
                    next_destination=item["next_destination"],
                    history=[
                        HistoryEventRecord(
                            timestamp=event["timestamp"],
                            id=event["id"],
                            name=event["name"],
                        )
                        for event in item["history"]
                    ],
                )
                for item in payload["ship_report"]["ships"]
            ],
        )

    port_report = None
    if payload.get("port_report"):
        port_report = PortArrivalsReport(
            cutoff_time=payload["port_report"].get("cutoff_time") or 0.0,
            ports=[
                PortArrivalRecord(
                    port_id=item["port_id"],
                    port_name=item["port_name"],
                    count_mode=item.get("count_mode"),
                    days=[
                        PortArrivalDay(
                            day=day["day"],
                            general_cargo=day["general_cargo"],
                            container=day["container"],
                            roro=day["roro"],
                            drybulk=day["drybulk"],
                            tanker=day["tanker"],
                            default_count=day["default_count"],
                            total=day["total"],
                        )
                        for day in item["days"]
                    ],
                )
                for item in payload["port_report"]["ports"]
            ],
        )

    return RunResult(
        exit_code=payload["exit_code"],
        final_time=payload["final_time"],
        report_mode=payload["report_mode"],
        cutoff_time=payload.get("cutoff_time") or 0.0,
        suez_daily_entries={int(day): count for day, count in payload.get("suez_daily_entries", {}).items()},
        ship_report=ship_report,
        port_report=port_report,
        stuck_ships=[
            StuckShipRecord(
                ship_id=item["ship_id"],
                ship_type=item["ship_type"],
                timestamp=item["timestamp"],
                current_node=item["current_node"],
                reason=item["reason"],
                older_history_id=item["older_history_id"],
                newer_history_id=item["newer_history_id"],
            )
            for item in payload.get("stuck_ships", [])
        ],
    )


def run(
    config: RunConfig | None = None,
    *,
    report: str = "ship",
    cutoff_time: float | None = None,
    output_path: str | Path | None = None,
    warm_start_output_path: str | Path | None = None,
    progress_callback: Callable[[ProgressEvent], None] | None = None,
) -> RunResult:
    if report not in {"ship", "port"}:
        raise ValueError("report must be 'ship' or 'port'.")
    if output_path is not None and report != "ship":
        raise ValueError("output_path is only supported for report='ship'.")

    effective = config or default_config()
    with ExitStack() as stack:
        params_payload = _serialize_params(effective, stack, report)
        if cutoff_time is not None:
            params_payload["final_ship_history_cutoff_time"] = cutoff_time
        temp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        params_path = temp_dir / "params.json"
        params_path.write_text(json.dumps(params_payload), encoding="utf-8")

        request = {
            "params_path": str(params_path),
            "seed": effective.seed,
            "endtime": effective.endtime,
            "use_port_queues": effective.use_port_queues,
            "use_pass_queues": effective.use_pass_queues,
            "resample_unreachable_destination": effective.resample_unreachable_destination,
            "port_arrival_count_mode": effective.port_arrival_count_mode,
            "show_progress": effective.show_progress,
            "suppress_output": effective.suppress_native_output,
            "closure_duration": effective.closure_duration,
            "closure_start": effective.closure_start,
            "chokepoints": list(effective.chokepoints),
            "chokepoint_durations": list(effective.chokepoint_durations),
            "chokepoint_knowledge_levels": list(effective.chokepoint_knowledge_levels),
            "report_mode": report,
            "markov_cache_dir": params_payload["markov_cache_dir"],
        }
        if effective.warm_start_seed is not None:
            request["warm_start_seed"] = effective.warm_start_seed
        if output_path is not None:
            request["ship_history_output_path"] = str(Path(output_path).resolve())
        if effective.warm_start_path is not None:
            request["warm_start_path"] = str(Path(effective.warm_start_path).resolve())
        if warm_start_output_path is not None:
            request["warm_start_output_path"] = str(
                Path(warm_start_output_path).resolve()
            )
        native_progress_callback = None
        if progress_callback is not None:
            native_progress_callback = lambda payload: progress_callback(
                ProgressEvent(
                    phase=payload["phase"],
                    percent=payload["percent"],
                    sim_time=payload["sim_time"],
                    endtime=payload["endtime"],
                    seed=payload["seed"],
                    message=payload["message"],
                )
            )

        result = _result_from_payload(
            invoke_native(request, progress_callback=native_progress_callback)
        )

    return result
