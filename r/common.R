suppressPackageStartupMessages({
  library(data.table)
  library(dplyr)
  library(tidyr)
  library(lubridate)
  library(ggplot2)
})

categories <- c("Theft", "Burglary", "Auto Theft", "Robbery")
crime_colors <- setNames(c("#286888", "#A74F29", "#397451", "#80518C"), categories)
study_start <- as.Date("2003-01-01")
study_end <- as.Date("2024-06-30")
study_period <- "January 2003 to June 2024"
apd_source <- "Source: Austin Police Department Crime Reports, archived extract (2026-12-03 filename)."
input_root <- Sys.getenv("AUSTIN_DATA_ROOT", ".")

require_file <- function(path) {
  if (!file.exists(path)) {
    stop("Required file unavailable: ", path,
         ". See r/README.md and data/README.md for input setup.", call. = FALSE)
  }
  path
}

require_columns <- function(actual, expected, source_name) {
  missing <- setdiff(expected, actual)
  if (length(missing)) {
    stop(source_name, " is missing columns: ", paste(missing, collapse = ", "), call. = FALSE)
  }
}

parse_date <- function(raw) {
  # Parse unique strings once and round-trip to reject impossible dates.
  values <- unique(raw)
  normalized <- sub("^(\\d)/", "0\\1/", values, perl = TRUE)
  normalized <- sub("/(\\d)/", "/0\\1/", normalized, perl = TRUE)
  parsed <- as.Date(normalized, format = "%m/%d/%Y")
  valid <- !is.na(parsed) & format(parsed, "%m/%d/%Y") == normalized
  parsed[!valid] <- NA
  parsed[match(raw, values)]
}

read_incidents <- function() {
  path <- require_file(file.path(input_root, "Crime_Reports_20261203.csv"))
  fields <- c("Category Description", "Occurred Date", "Report Date",
              "Occurred Date Time", "Census Block Group")
  require_columns(names(fread(path, nrows = 0, colClasses = "character")), fields, path)
  rows <- fread(path, select = fields, colClasses = "character", na.strings = NULL)
  if (!nrow(rows)) stop("The APD archive contains no incident rows.")
  setnames(rows, fields,
           c("raw_category", "occurrence_raw", "report_raw", "timestamp_raw", "raw_cbg"))
  rows[, occurred := parse_date(occurrence_raw)]
  rows[, reported := parse_date(trimws(report_raw))]
  activity <- intersect(unique(rows$occurred), unique(parse_date(rows$report_raw)))
  target <- rows[trimws(raw_category) %chin% categories]
  target[, category := factor(trimws(raw_category), levels = categories)]
  target[, in_study := between(occurred, study_start, study_end)]
  if (!all(categories %in% as.character(target[in_study == TRUE, category]))) {
    stop("Expected all four crime categories in the study occurrence window.")
  }
  list(target = target, activity = activity, source_rows = nrow(rows))
}

occurrence_clock <- function(raw) {
  cleaned <- gsub("\\s+", " ", trimws(raw))
  shape <- grepl("^[0-9]{1,2}/[0-9]{1,2}/[0-9]{4} ([0-9]|[01][0-9]|2[0-3]):[0-5][0-9]$",
                 cleaned)
  date <- parse_date(sub(" .*", "", cleaned[shape]))
  hours <- as.integer(sub(".* ([0-9]+):.*", "\\1", cleaned[shape]))
  out <- tibble(timestamp_date = rep(as.Date(NA_character_), length(raw)),
                timestamp_hour = rep(NA_integer_, length(raw)))
  out$timestamp_date[shape] <- date
  out$timestamp_hour[shape] <- ifelse(is.na(date), NA_integer_, hours)
  out
}

research_theme <- function() {
  theme_minimal(base_size = 12) +
    theme(panel.grid.minor = element_blank(), plot.title = element_text(face = "bold"),
          plot.caption = element_text(hjust = 0, size = 8),
          legend.position = "bottom", strip.text = element_text(face = "bold"),
          plot.background = element_rect(fill = "white", colour = NA))
}

save_figure <- function(plot, name, width = 10, height = 6) {
  directory <- file.path("results", "r_figures")
  dir.create(directory, recursive = TRUE, showWarnings = FALSE)
  ggsave(file.path(directory, paste0(name, ".png")), plot, width = width,
         height = height, dpi = 300, bg = "white")
}

save_table <- function(table, name) {
  directory <- file.path("results", "r_tables")
  dir.create(directory, recursive = TRUE, showWarnings = FALSE)
  fwrite(table, file.path(directory, paste0(name, ".csv")), na = "")
}

run_standalone <- function(analysis, script_name) {
  command <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(command) == 1L && basename(sub("^--file=", "", command)) == script_name) {
    analysis(read_incidents())
  }
}

