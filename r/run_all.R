source("r/01_report_delay_analysis.R")
source("r/02_temporal_patterns.R")
source("r/03_spatial_visualization.R")

incidents <- read_incidents()
message("APD archive rows scanned: ", format(incidents$source_rows, big.mark = ","))
message("Running reporting-delay analysis")
report_delay_analysis(incidents)
message("Running temporal analysis")
temporal_patterns(incidents)
message("Running spatial analysis")
spatial_visualization(incidents)
message("Outputs are in results/r_figures and results/r_tables.")

