source("r/common.R")

temporal_patterns <- function(incidents) {
  study <- incidents$target[in_study == TRUE] |> as_tibble()
  study <- bind_cols(study, occurrence_clock(study$timestamp_raw)) |>
    mutate(
      timestamp_status = case_when(
        trimws(timestamp_raw) == "" ~ "Missing",
        is.na(timestamp_date) ~ "Invalid",
        timestamp_date != occurred ~ "Date disagrees with Occurred Date",
        TRUE ~ "Usable"
      ),
      weekday = factor(wday(occurred, week_start = 1), levels = 1:7,
                       labels = c("Monday", "Tuesday", "Wednesday", "Thursday",
                                  "Friday", "Saturday", "Sunday"))
    )
  quality <- study |> count(category, timestamp_status, name = "reported_incidents") |>
    complete(category, timestamp_status = c("Missing", "Invalid",
                                          "Date disagrees with Occurred Date", "Usable"),
             fill = list(reported_incidents = 0L))
  save_table(quality, "temporal_timestamp_quality")
  weekdays <- study |> count(category, weekday, name = "reported_incidents")
  save_table(weekdays, "temporal_weekday_counts")
  usable <- filter(study, timestamp_status == "Usable")
  if (!nrow(usable)) stop("No valid occurrence timestamps agree with Occurred Date.")
  hourly <- usable |> count(category, weekday, hour = timestamp_hour, name = "reported_incidents") |>
    complete(category, weekday, hour = 0:23, fill = list(reported_incidents = 0L))
  save_table(hourly, "temporal_hour_weekday_counts")

  save_figure(
    ggplot(hourly, aes(hour, weekday, fill = reported_incidents)) + geom_tile() +
      facet_wrap(~ category) +
      scale_fill_viridis_c(trans = scales::pseudo_log_trans(sigma = 100),
                           breaks = c(0, 100, 500, 2000, 8000), labels = scales::label_comma()) +
      scale_x_continuous(breaks = c(seq(0, 21, 3), 23)) +
      scale_y_discrete(limits = rev) +
      labs(title = "Reported incidents by hour and weekday",
           subtitle = paste(study_period, "|", scales::comma(nrow(usable)),
                            "records with usable local occurrence timestamps"),
           x = "Local clock hour", y = NULL, fill = "Reported incidents",
           caption = apd_source) + research_theme() +
      theme(panel.grid = element_blank(), legend.key.width = grid::unit(1.6, "cm")),
    "temporal_hour_weekday", width = 11, height = 7
  )

  monthly <- study |> count(category, month_start = floor_date(occurred, "month"),
                            name = "reported_incidents") |>
    complete(category, month_start = seq(study_start, floor_date(study_end, "month"), by = "month"),
             fill = list(reported_incidents = 0L))
  save_table(monthly, "temporal_monthly_counts")
  annual <- monthly |> mutate(year = year(month_start), month = month(month_start)) |>
    group_by(category, year) |> summarize(
      observed_months = n(), reported_incidents_observed = sum(reported_incidents),
      jan_jun_reported_incidents = sum(reported_incidents[month <= 6]), .groups = "drop"
    ) |> arrange(category, year) |> group_by(category) |>
    mutate(jan_jun_yoy_pct = if_else(lag(jan_jun_reported_incidents) > 0,
                                   100 * (jan_jun_reported_incidents / lag(jan_jun_reported_incidents) - 1),
                                   NA_real_)) |> ungroup()
  save_table(annual, "temporal_annual_comparison")
  complete_months <- monthly |> filter(year(month_start) < 2024) |>
    mutate(year = year(month_start), month = month(month_start), season = factor(
      c("Winter", "Winter", "Spring", "Spring", "Spring", "Summer",
        "Summer", "Summer", "Autumn", "Autumn", "Autumn", "Winter")[month],
      levels = c("Winter", "Spring", "Summer", "Autumn")
    ))
  seasonal_leaders <- complete_months |> group_by(category, year, season) |>
    summarize(season_count = sum(reported_incidents), .groups = "drop_last") |>
    mutate(leading_season = season_count == max(season_count)) |> ungroup() |>
    group_by(category, season) |> summarize(years_at_peak = sum(leading_season), .groups = "drop")
  seasonal <- complete_months |>
    group_by(category, season) |>
    summarize(observed_months = n(), mean_monthly = mean(reported_incidents),
              reported_incidents = sum(reported_incidents), .groups = "drop") |>
    left_join(seasonal_leaders, by = c("category", "season"))
  save_table(seasonal, "temporal_seasonal_counts")
  monthly_profile <- monthly |> filter(year(month_start) < 2024) |>
    group_by(category, month = month(month_start)) |>
    summarize(mean_monthly = mean(reported_incidents), .groups = "drop")
  save_table(monthly_profile, "temporal_calendar_month_profile")

  line_style <- list(facet_wrap(~ category, scales = "free_y"),
                     scale_colour_manual(values = crime_colors, guide = "none"),
                     scale_y_continuous(labels = scales::label_comma()), research_theme())
  save_figure(
    ggplot(monthly, aes(month_start, reported_incidents, colour = category)) +
      geom_line(linewidth = 0.55) + line_style +
      scale_x_date(date_breaks = "4 years", date_labels = "%Y") +
      labs(title = "Monthly reported incidents", subtitle = paste(study_period, "| 2024 ends in June"),
           x = "Occurrence month", y = "Reported incidents per month", caption = apd_source),
    "temporal_monthly", height = 7
  )
  save_figure(
    ggplot(annual, aes(year, jan_jun_reported_incidents, colour = category)) +
      geom_line(linewidth = 0.7) + geom_point(size = 1.3) + line_style +
      scale_x_continuous(breaks = seq(2004, 2024, 4)) +
      labs(title = "Year-over-year comparison of January–June incidents",
           subtitle = "2003–2024 | The same six occurrence months are used for every year",
           x = "Occurrence year", y = "January–June reported incidents", caption = apd_source),
    "temporal_year_over_year", height = 7
  )
  save_figure(
    ggplot(seasonal, aes(season, mean_monthly, fill = category)) + geom_col(width = 0.7) +
      facet_wrap(~ category, scales = "free_y") +
      scale_fill_manual(values = crime_colors, guide = "none") +
      scale_y_continuous(labels = scales::label_comma()) +
      labs(title = "Seasonal distribution of reported incidents",
           subtitle = "January 2003 to December 2023 | Mean monthly counts by occurrence season",
           x = NULL, y = "Mean reported incidents per month", caption = apd_source) +
      research_theme(), "temporal_seasonal", height = 7
  )
}

run_standalone(temporal_patterns, "02_temporal_patterns.R")

