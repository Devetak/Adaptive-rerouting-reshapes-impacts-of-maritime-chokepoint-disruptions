from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class ShipTypeConfig:
    name: str
    count: int
    markov_file: str | None = None
    speed_knots: float | None = None


@dataclass(slots=True)
class EdgeClosure:
    edge_name: str
    time_of_disruption: float
    length_of_disruption: float
    new_capacity: int
    predictability: str | None = None


@dataclass(slots=True)
class PortDisruption:
    port_name: str
    time_of_disruption: float
    length_of_disruption: float
    sampling_percentage: float
    delta_port_service_change: int


@dataclass(slots=True)
class RunConfig:
    seed: int = 1
    endtime: float = 100.0
    network_file: str | None = None
    legend_file: str | None = None
    ship_type_configs: list[ShipTypeConfig] = field(default_factory=list)
    verbose: bool = False
    debug_logging: bool = False
    profile_markov_loading: bool = False
    markov_cache_logging: bool = False
    markov_binary_cache: bool = True
    markov_cache_dir: str | None = None
    service_time_shape_k: float = 1.0
    idle_time_shape_k: float = 1.0
    use_port_queues: bool = False
    use_pass_queues: bool = False
    suez_daily_capacity: int = 0
    resample_unreachable_destination: bool = False
    port_arrival_count_mode: str = "service_start"
    final_ship_history_cutoff_time: float | None = None
    closures: list[EdgeClosure] = field(default_factory=list)
    port_disruptions: list[PortDisruption] = field(default_factory=list)
    closure_duration: float | None = None
    chokepoints: list[str] = field(default_factory=list)
    chokepoint_durations: list[float] = field(default_factory=list)
    chokepoint_knowledge_levels: list[str] = field(default_factory=list)
    closure_start: float | None = None
    warm_start_path: str | None = None
    warm_start_seed: int | None = None
    show_progress: bool = False
    suppress_native_output: bool = True


@dataclass(slots=True)
class HistoryEventRecord:
    timestamp: float
    id: int
    name: str


@dataclass(slots=True)
class ShipHistoryRecord:
    ship_id: int
    ship_type: str
    final_location: str
    next_destination: str
    history: list[HistoryEventRecord]


@dataclass(slots=True)
class ShipHistoryReport:
    cutoff_time: float
    ships: list[ShipHistoryRecord]


@dataclass(slots=True)
class PortArrivalDay:
    day: int
    general_cargo: int
    container: int
    roro: int
    drybulk: int
    tanker: int
    default_count: int
    total: int


@dataclass(slots=True)
class PortArrivalRecord:
    port_id: int
    port_name: str
    days: list[PortArrivalDay]
    count_mode: str | None = None


@dataclass(slots=True)
class PortArrivalsReport:
    cutoff_time: float
    ports: list[PortArrivalRecord]


@dataclass(slots=True)
class StuckShipRecord:
    ship_id: int
    ship_type: str
    timestamp: float
    current_node: str
    reason: str
    older_history_id: int
    newer_history_id: int


@dataclass(slots=True)
class RunResult:
    exit_code: int
    final_time: float
    report_mode: str
    cutoff_time: float
    ship_report: ShipHistoryReport | None
    port_report: PortArrivalsReport | None
    stuck_ships: list[StuckShipRecord]
    suez_daily_entries: dict[int, int] = field(default_factory=dict)


@dataclass(slots=True)
class ProgressEvent:
    phase: str
    percent: int
    sim_time: float
    endtime: float
    seed: int
    message: str
