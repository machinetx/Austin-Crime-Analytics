source("r/common.R")

scenario_a_geography <- function() {
  geography <- file.path(input_root, "data", "geography")
  census_layer <- function(layer, query) {
    path <- normalizePath(require_file(file.path(geography, paste0(layer, ".zip"))), winslash = "/")
    archive <- paste0("/vsizip/{", path, "}/", layer, ".shp")
    sf::st_read(archive, query = query, quiet = TRUE, stringsAsFactors = FALSE)
  }
  blocks <- census_layer("tl_2020_48_bg", "SELECT GEOID FROM tl_2020_48_bg")
  city <- census_layer("tl_2020_48_place",
                      "SELECT GEOID FROM tl_2020_48_place WHERE GEOID = '4805000'")
  require_columns(names(blocks), "GEOID", "2020 Texas block groups")
  require_columns(names(city), "GEOID", "2020 Texas places")
  official <- blocks$GEOID
  stopifnot(is.character(official), !anyDuplicated(official),
            all(grepl("^48[0-9]{10}$", official)), nrow(city) == 1L,
            !is.na(sf::st_crs(city)), !is.na(sf::st_crs(blocks)))

  # The published common primary-test CBG cohort carries the authoritative
  # Scenario A keys. Use it instead of recalculating representative points
  # with a potentially different GEOS release.
  path <- require_file("results/metrics/cbg_comparison.csv")
  scores <- fread(path, colClasses = list(character = c("geoid", "model")))
  require_columns(names(scores), c("geoid", "model", "n"), path)
  keys <- scores[model == "xgboost", .(geoid, n)]
  stopifnot(nrow(keys) == 603L, !anyDuplicated(keys$geoid), all(keys$n == 208),
            all(keys$geoid %in% official))
  selected <- blocks[match(keys$geoid, official), ]
  names(selected)[names(selected) == "GEOID"] <- "geoid"
  project <- function(layer) sf::st_make_valid(sf::st_transform(layer, 3083))
  list(blocks = project(selected), city = project(city), official = official)
}

spatial_visualization <- function(incidents) {
  geography <- scenario_a_geography()
  keys <- geography$blocks$geoid
  study <- incidents$target[in_study == TRUE & raw_category %chin% categories] |>
    as_tibble() |>
    mutate(
      geoid = if_else(grepl("^[0-9]{10}$", raw_cbg), paste0("48", raw_cbg), NA_character_),
      geography_status = case_when(
        trimws(raw_cbg) == "" ~ "Missing CBG",
        !geoid %in% geography$official ~ "Unmatched CBG",
        !geoid %in% keys ~ "Official CBG outside Scenario A",
        TRUE ~ "Scenario A"
      )
    )
  quality <- study |> count(category, geography_status, name = "reported_incidents") |>
    complete(category, geography_status = c("Missing CBG", "Unmatched CBG",
                                             "Official CBG outside Scenario A", "Scenario A"),
             fill = list(reported_incidents = 0L))
  save_table(quality, "spatial_join_quality")
  assigned <- study |> filter(geography_status == "Scenario A")
  reference <- fread(require_file("results/eda/geographic_rule_comparison.csv"))
  require_columns(names(reference), c("scenario", "target_records", "temporal_target_records"),
                  "Published geographic rule comparison")
  if (nrow(assigned) != reference[scenario == "A", target_records] ||
      nrow(study) != reference[scenario == "A", temporal_target_records]) {
    stop("APD counts do not match the archived Scenario A audit. Check the archive and data definitions.")
  }

  # Recreate the Phase 2 citywide coverage calendar from all APD source rows.
  # The weekly mean includes only complete, covered weeks in both terms.
  calendar <- tibble(day = seq(study_start, study_end, by = "day")) |>
    mutate(week_start = floor_date(day, "week", week_start = 1),
           source_activity = day %in% incidents$activity) |>
    group_by(week_start) |>
    summarize(study_days = n(), coverage_proxy = all(source_activity),
              complete_week = study_days == 7, .groups = "drop")
  save_table(calendar, "spatial_week_coverage")
  covered <- filter(calendar, coverage_proxy, complete_week)$week_start
  if (!length(covered)) stop("There are no complete covered weeks for the Scenario A weekly mean.")
  assigned <- assigned |> mutate(
    week_start = floor_date(occurred, "week", week_start = 1),
    covered_complete_week = week_start %in% covered
  )
  counts <- assigned |> group_by(geoid, category) |>
    summarize(reported_incidents = n(), covered_week_incidents = sum(covered_complete_week),
              .groups = "drop") |>
    complete(geoid = keys, category,
             fill = list(reported_incidents = 0L, covered_week_incidents = 0L))
  all_counts <- counts |> group_by(geoid) |>
    summarize(reported_incidents = sum(reported_incidents),
              covered_week_incidents = sum(covered_week_incidents), .groups = "drop") |>
    mutate(category = "All")
  counts <- bind_rows(all_counts, counts) |>
    mutate(complete_covered_weeks = length(covered),
           average_weekly_reported_incidents = covered_week_incidents / complete_covered_weeks)
  stopifnot(nrow(counts) == 603L * 5L, sum(all_counts$reported_incidents) == nrow(assigned))
  save_table(counts, "spatial_cbg_counts")

  periods <- c("2003–2010", "2011–2017", "2018–June 2024")
  historical <- assigned |> mutate(period = cut(
    occurred, breaks = as.Date(c("2003-01-01", "2011-01-01", "2018-01-01", "2024-07-01")),
    labels = periods, right = FALSE
  )) |> count(geoid, period, name = "reported_incidents") |>
    complete(geoid = keys, period, fill = list(reported_incidents = 0L)) |>
    mutate(observed_months = c(96L, 84L, 78L)[match(period, periods)],
           mean_monthly_reported_incidents = reported_incidents / observed_months)
  stopifnot(nrow(historical) == 603L * 3L, sum(historical$reported_incidents) == nrow(assigned))
  save_table(historical, "spatial_historical_counts")

  # Combine the two extents without clipping boundary-crossing CBG polygons.
  extent <- sf::st_bbox(c(sf::st_geometry(geography$blocks), sf::st_geometry(geography$city)))
  map_source <- paste(apd_source, "\nGeography: U.S. Census Bureau 2020 TIGER/Line block groups and Austin place.")
  plot_map <- function(values, metric, limits, title, subtitle, legend,
                       transform = "sqrt", breaks = scales::breaks_extended(n = 4)) {
    mapped <- inner_join(geography$blocks, values, by = "geoid")
    stopifnot(nrow(mapped) == nrow(values))
    ggplot(mapped) +
      geom_sf(aes(fill = .data[[metric]]), colour = "#75818A", linewidth = 0.12) +
      geom_sf(data = geography$city, fill = NA, colour = "#293944", linewidth = 0.28,
              inherit.aes = FALSE) +
      coord_sf(xlim = extent[c("xmin", "xmax")], ylim = extent[c("ymin", "ymax")], datum = NA) +
      scale_fill_gradientn(colours = c("#F0F5F8", "#A2CBD3", "#438BA1", "#153D59"),
                           transform = transform, limits = limits, breaks = breaks,
                           labels = scales::label_comma()) +
      labs(title = title, subtitle = subtitle, fill = legend, caption = map_source) +
      research_theme() + theme(panel.grid = element_blank(), axis.text = element_blank(),
                               legend.key.width = grid::unit(2, "cm"))
  }
  category_limit <- max(counts$reported_incidents[counts$category != "All"])
  for (group in c("All", categories)) {
    values <- filter(counts, category == group)
    limit <- if (group == "All") max(values$reported_incidents) else category_limit
    title <- if (group == "All") "Reported incidents across all four crime categories" else
      paste(group, "reported incidents")
    slug <- gsub(" ", "_", tolower(group))
    save_figure(
      plot_map(values, "reported_incidents", c(0, limit), title,
               paste(study_period, "| Scenario A, 603 Census Block Groups"),
               "Reported incidents", transform = scales::pseudo_log_trans(sigma = 150),
               breaks = c(0, 100, 500, 2000, 10000)),
      paste0("spatial_", slug), width = 10, height = 8
    )
  }
  save_figure(
    plot_map(filter(counts, category == "All"), "average_weekly_reported_incidents", NULL,
             "Average weekly reported incidents", paste0(study_period, " | Scenario A, ",
             scales::comma(length(covered)), " complete covered weeks across 603 CBGs"),
             "Reported incidents per week"), "spatial_weekly_average", width = 10, height = 8
  )
  save_figure(
    plot_map(historical, "mean_monthly_reported_incidents",
             c(0, max(historical$mean_monthly_reported_incidents)),
             "Historical distribution of reported incidents",
             "Scenario A, 603 Census Block Groups | 96, 84 and 78 observed months",
             "Reported incidents per month") +
      facet_wrap(~ period, nrow = 1),
    "spatial_historical", width = 14, height = 6
  )
}

run_standalone(spatial_visualization, "03_spatial_visualization.R")

