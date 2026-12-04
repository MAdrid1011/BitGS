from .core_tables import (
    generate_fig7_performance,
    generate_fig8_breakdown,
    generate_fig9_efficiency,
    generate_fig10_ablation,
    generate_table1_workloads,
    generate_table2_quality,
    generate_table3_cross_platform,
)
from .scalability import (
    generate_fig18_4dgs,
    generate_fig19_resolution,
    generate_figs15_to_17_sensitivity,
)
from .tech_analysis import (
    generate_fig11_dbl_analysis,
    generate_fig12_dbl_worst_case,
    generate_fig13_and_fig14_cbr,
)

__all__ = [
    "generate_table1_workloads",
    "generate_table2_quality",
    "generate_table3_cross_platform",
    "generate_fig7_performance",
    "generate_fig8_breakdown",
    "generate_fig9_efficiency",
    "generate_fig10_ablation",
    "generate_fig11_dbl_analysis",
    "generate_fig12_dbl_worst_case",
    "generate_fig13_and_fig14_cbr",
    "generate_figs15_to_17_sensitivity",
    "generate_fig18_4dgs",
    "generate_fig19_resolution",
]
