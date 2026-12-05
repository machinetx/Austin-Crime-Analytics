source("r/common.R")

delay_statistics <- function(delays, method) {
  summarize_group <- function(rows) {
    valid <- rows$delay[!is.na(rows$delay) & rows$delay >= 0]
    thresholds <- c(0, 30, 60, 90, 180, 365)
    tibble(
      day = thresholds,
      target_rows = nrow(rows),
      unknown_delay = sum(is.na(rows$delay)),
      negative_delay = sum(rows$delay < 0, na.rm = TRUE),
      valid_delays = length(valid),
      within_count = vapply(thresholds, function(day) sum(valid <= day), integer(1)),
      within_percent = if (length(valid)) 100 * within_count / length(valid) else NA_real_,
      median_days = if (length(valid)) median(valid) else NA_real_,
      p95_days = if (length(valid)) unname(quantile(valid, 0.95)) else NA_real_,
      max_days = if (length(valid)) max(valid) else NA_real_
    )
  }
  bind_rows(
    summarize_group(delays) |> mutate(category = "All"),
    delays |> group_by(category) |> group_modify(~ summarize_group(.x)) |> ungroup(),
    delays |> filter(year(occurred) == 2024) |> summarize_group() |> mutate(category = "All (Jan–Jun 2024)")
  ) |> mutate(date_basis = method, .before = 1)
}

report_delay_analysis <- function(incidents) {
  target <- as_tibble(incidents$target)
  clock <- occurrence_clock(target$timestamp_raw)
  target <- bind_cols(target, clock) |>
    mutate(
      date_delay = as.integer(reported - occurred),
      timestamp_delay = as.integer(reported - timestamp_date)
    )
  study <- filter(target, in_study)
  quality <- target |> group_by(category) |> summarize(
    archive_target_rows = n(),
    missing_occurrence_date = sum(trimws(occurrence_raw) == ""),
    invalid_occurrence_date = sum(is.na(occurred) & trimws(occurrence_raw) != ""),
    missing_report_date_archive = sum(trimws(report_raw) == ""),
    invalid_report_date_archive = sum(is.na(reported) & trimws(report_raw) != ""),
    study_target_rows = sum(in_study, na.rm = TRUE),
    missing_report_date_study = sum(in_study & trimws(report_raw) == "", na.rm = TRUE),
    invalid_report_date_study = sum(in_study & is.na(reported) & trimws(report_raw) != "", na.rm = TRUE),
    missing_timestamp_study = sum(in_study & trimws(timestamp_raw) == "", na.rm = TRUE),
    invalid_timestamp_study = sum(in_study & is.na(timestamp_date) & trimws(timestamp_raw) != "", na.rm = TRUE),
    timestamp_date_disagreements_study = sum(in_study & timestamp_date != occurred, na.rm = TRUE),
    reported_after_study_end = sum(in_study & reported > study_end, na.rm = TRUE),
    .groups = "drop"
  )
  save_table(quality, "delay_date_quality")
  stats <- bind_rows(
    delay_statistics(mutate(study, delay = date_delay), "Occurred Date"),
    delay_statistics(mutate(study, delay = timestamp_delay), "Occurred Date Time calendar date")
  )
  save_table(stats, "delay_thresholds")

  # Aggregate anomalous rows by magnitude and disagreement. Never export dates or incident IDs.
  negative <- study |> filter(date_delay < 0 | timestamp_delay < 0) |>
    mutate(date_relationship = case_when(
      is.na(timestamp_date) ~ "Timestamp unavailable",
      timestamp_date == occurred ~ "Occurrence fields agree",
      TRUE ~ "Occurrence fields disagree"
    )) |>
    count(category, date_delay, timestamp_delay, date_relationship, name = "records")
  if (!nrow(negative)) {
    negative <- tibble(category = "All", date_delay = NA_integer_, timestamp_delay = NA_integer_,
                       date_relationship = "No negative delays", records = 0L)
  }
  save_table(negative, "negative_delay_diagnostics")

  published <- require_file("results/eda/reporting_delay_summary.csv")
  archived <- fread(published)
  require_columns(names(archived), c("group", "value", "within_90d_count", "nonnegative_known_delay"), published)
  reference <- archived[group == "all" & value == "All"]
  stopifnot(nrow(reference) == 1L)
  comparison <- stats |> filter(category == "All", day == 90) |>
    transmute(date_basis, valid_delays, within_90d = within_count, within_90d_percent = within_percent,
              archived_valid_delays = reference$nonnegative_known_delay,
              archived_within_90d = reference$within_90d_count,
              difference_pp = within_percent - 100 * archived_within_90d / archived_valid_delays)
  save_table(comparison, "delay_audit_reconciliation")

  valid <- filter(study, date_delay >= 0)
  if (!nrow(valid)) stop("No usable nonnegative delays in the study window.")
  refs <- geom_vline(xintercept = c(90, 180, 365), linetype = "dashed", colour = "grey40")
  window <- list(coord_cartesian(xlim = c(0, 390)),
                 scale_x_continuous(breaks = c(0, 30, 90, 180, 270, 365)))
  colours <- scale_colour_manual(values = crime_colors)
  caption <- paste(apd_source, "Dashed lines mark 90, 180 and 365 days.", sep = "\n")
  subtitle <- paste(study_period, "| Report Date minus Occurred Date, in calendar days")
  save_figure(
    ggplot(valid, aes(date_delay)) +
      geom_histogram(binwidth = 7, boundary = 0, closed = "left", fill = "#286888") +
      refs + window + scale_y_continuous(trans = scales::pseudo_log_trans(base = 10),
                                        breaks = c(0, 10, 100, 1000, 10000, 100000),
                                        labels = scales::label_comma()) +
      labs(title = "Distribution of reporting delays", subtitle = subtitle,
           x = "Reporting delay (days)", y = "Reported incidents (pseudo-log scale)",
           caption = paste(caption, "\nDisplay focuses on the first 390 days. The summary table includes the full tail.")) +
      research_theme(),
    "delay_histogram"
  )
  # Compute density over the plotted segment, scaled by the share of each category
  # in that segment. Use a common bandwidth and reflect at the day-zero boundary.
  density <- valid |> group_by(category) |> group_modify(~ {
    observed <- .x$date_delay[.x$date_delay <= 430]
    estimate <- stats::density(c(observed, -observed), bw = 3, from = 0, to = 390, n = 512)
    tibble(day = estimate$x, density = 2 * estimate$y * length(observed) / nrow(.x))
  })
  save_figure(
    ggplot(density, aes(day, density, colour = category)) + geom_line(linewidth = 0.8) +
      refs + window + colours + scale_y_continuous(trans = scales::pseudo_log_trans(sigma = 0.0001)) +
      labs(title = "Reporting delay density by crime category", subtitle = subtitle,
           x = "Reporting delay (days)", y = "Density (pseudo-log scale)", colour = NULL,
           caption = paste(caption, "\nGaussian smoothing with a three-day bandwidth and reflection at day zero.")) +
      research_theme(),
    "delay_density"
  )
  ecdf <- bind_rows(
    valid |> count(date_delay, name = "records") |> mutate(category = "All"),
    valid |> count(category, date_delay, name = "records")
  ) |> arrange(date_delay) |> group_by(category) |>
    mutate(fraction = cumsum(records) / sum(records)) |> ungroup()
  save_figure(
    ggplot(ecdf, aes(date_delay, fraction, colour = category)) +
      geom_step(linewidth = 0.75) + refs + window +
      scale_colour_manual(values = c(crime_colors, All = "#232323")) +
      scale_y_continuous(labels = scales::label_percent()) +
      labs(title = "Cumulative share of reports by reporting delay", subtitle = subtitle,
           x = "Reporting delay (days)", y = "Share of usable nonnegative delays",
           colour = NULL, caption = caption) + research_theme(),
    "delay_ecdf"
  )
}

run_standalone(report_delay_analysis, "01_report_delay_analysis.R")

