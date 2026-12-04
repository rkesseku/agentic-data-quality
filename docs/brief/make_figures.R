# Build the brief figures from the committed offline run in docs/results/offline_results.json.
# Figures: a pipeline diagram, detection by planted issue type, and the cost of each
# framework's agent loop (LLM calls and per-table latency).
# Run from the repository root:  Rscript docs/brief/make_figures.R

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = FALSE)
HERE <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(HERE, "theme_brief.R"))
FIG <- file.path(HERE, "figures")
RES <- file.path(dirname(HERE), "results")
dir.create(FIG, showWarnings = FALSE)

ORDER  <- c("rules_baseline", "pydantic_ai", "crewai", "autogen")
LABELS <- c(rules_baseline = "Rules\nbaseline", pydantic_ai = "PydanticAI",
            crewai = "CrewAI", autogen = "AutoGen")
COLS   <- c(rules_baseline = BRIEF_PAL[["slate"]], pydantic_ai = BRIEF_PAL[["navy"]],
            crewai = BRIEF_PAL[["ochre"]], autogen = BRIEF_PAL[["teal"]])

result <- fromJSON(file.path(RES, "offline_results.json"), simplifyVector = FALSE)

# ---- Figure 1: pipeline ------------------------------------------------------
architecture <- function() {
  nodes <- data.frame(
    id = c("tables", "tools", "auditors", "report", "eval", "delivery"),
    x  = c(1.15, 3.85, 6.65, 9.55, 8.10, 2.50),
    y  = c(2.60, 2.60, 2.60, 2.60, 0.70, 0.70),
    w  = c(2.20, 2.20, 2.60, 2.30, 5.20, 4.90),
    h  = c(1.50, 1.50, 1.50, 1.50, 1.20, 1.20),
    title = c("Synthetic tables", "Toolbox", "Four auditors", "AuditReport",
              "Evaluate against planted truth", "Delivery"),
    body = c("15 encounter tables\n1,200 rows, 2 batches\nplanted issues with\nknown column + type",
             "8 deterministic\npandas checks\nJSON results\nsame for every auditor",
             "rules baseline (no model)\nPydanticAI agent\nCrewAI profiler + reviewer\nAutoGen analyst + critic",
             "Pydantic schema\ncolumn, issue type,\nseverity, evidence,\nsuggested fix",
             "precision, recall, F1 on (column, issue type)\nbootstrap CI over tables, schema-valid rate\nlatency, LLM calls, tool calls",
             "Jenkinsfile: ruff, pytest, offline gate,\nDocker build, Ansible deploy\nAnsible role: env file, container, /health"),
    kind = c("plain", "plain", "main", "plain", "accent", "plain")
  )
  # Delivery box keeps the fourth line of the original diagram
  nodes$body[6] <- paste0(nodes$body[6], "\nGitHub Actions runs and checks both")
  nodes$h[5:6] <- 1.36
  edges <- data.frame(
    x    = c(2.25, 4.95, 7.95, 9.55, 1.15),
    y    = c(2.60, 2.60, 2.60, 1.85, 1.85),
    xend = c(2.75, 5.35, 8.40, 9.55, 6.20),
    yend = c(2.60, 2.60, 2.60, 1.38, 1.38)
  )
  notes <- data.frame(x = 3.55, y = 1.72, label = "ground truth", angle = -7)
  p <- diagram_titled(nodes, edges, notes, xlim = c(0, 10.75), ylim = c(0, 3.38),
                      size = 2.75, title_size = 3.05, title_off = 0.16, body_off = 0.44)
  save_brief(p, file.path(FIG, "architecture.png"), width = 6.5, height = 2.05)
}

# ---- Figure 2: recall by planted issue type ---------------------------------
pairs <- function(lst) vapply(lst, function(t) paste(t[[1]], t[[2]], sep = "\r"), "")

detection_by_type <- function(result) {
  runs <- result$runs$rules_baseline
  rows <- do.call(rbind, lapply(runs, function(r) {
    found <- pairs(r$predicted)
    if (!length(r$truth)) return(NULL)
    data.frame(type = vapply(r$truth, function(t) t[[2]], ""),
               hit = pairs(r$truth) %in% found)
  }))
  # The offline run gives identical predictions for all four auditors
  for (fw in ORDER[-1]) {
    other <- result$runs[[fw]]
    same <- all(mapply(function(a, b) identical(sort(pairs(a$predicted)), sort(pairs(b$predicted))),
                       runs, other))
    if (!same) stop(fw, " differs from the rules baseline")
  }
  d <- aggregate(hit ~ type, rows, function(z) c(found = sum(z), total = length(z)))
  d <- data.frame(type = d$type, found = d$hit[, "found"], total = d$hit[, "total"])
  d$recall <- d$found / d$total
  d <- d[order(d$recall, d$type), ]
  d$label <- gsub("_", " ", d$type)
  d$label <- factor(d$label, levels = d$label)
  d$full <- d$recall >= 1
  p <- ggplot(d, aes(x = recall, y = label, fill = full)) +
    geom_col(width = 0.62) +
    geom_text(aes(x = 1.02, label = sprintf("%d of %d", found, total)), hjust = 0,
              family = BRIEF_FONT, size = 2.9, colour = BRIEF_INK) +
    scale_fill_manual(values = c(`TRUE` = BRIEF_HILITE, `FALSE` = BRIEF_BASE), guide = "none") +
    scale_x_continuous(limits = c(0, 1.17), breaks = seq(0, 1, 0.25),
                       labels = c("0", "0.25", "0.50", "0.75", "1"), expand = c(0, 0)) +
    labs(x = "Recall (found / planted), identical for all four auditors", y = NULL) +
    theme_brief(base_size = 9, grid = "x") +
    theme(axis.line.x = element_blank(), panel.grid.major.y = element_blank())
  save_brief(p, file.path(FIG, "detection_by_type.png"), width = 5.2, height = 1.7)
}

# ---- Figure 3: loop cost ------------------------------------------------------
loop_cost <- function(result) {
  m <- result$metrics
  calls <- data.frame(fw = factor(ORDER, levels = ORDER),
                      v = vapply(ORDER, function(f) m[[f]]$llm_calls_mean, 0))
  calls$lab <- sub("\\.0$", "", sprintf("%.1f", calls$v))
  p1 <- ggplot(calls, aes(fw, v, fill = fw)) +
    geom_col(width = 0.62) +
    geom_text(aes(label = lab), vjust = -0.45, family = BRIEF_FONT, size = 2.9) +
    scale_fill_manual(values = COLS, guide = "none") +
    scale_x_discrete(labels = LABELS) +
    scale_y_continuous(limits = c(0, 26), expand = c(0, 0)) +
    labs(x = NULL, y = "LLM calls per table (mean)") +
    theme_brief(base_size = 9)

  set.seed(0)
  lat <- do.call(rbind, lapply(ORDER, function(f) {
    v <- vapply(result$runs[[f]], function(r) r$latency_s, 0)
    data.frame(fw = f, lat = v, jit = runif(length(v), -0.15, 0.15))
  }))
  lat$xi <- match(lat$fw, ORDER) + lat$jit
  med <- data.frame(xi = seq_along(ORDER), fw = ORDER,
                    med = vapply(ORDER, function(f) m[[f]]$latency_s_median, 0))
  p2 <- ggplot() +
    geom_point(data = lat, aes(xi, lat, colour = fw), size = 1.1, alpha = 0.85, stroke = 0) +
    geom_segment(data = med, aes(x = xi - 0.28, xend = xi + 0.28, y = med, yend = med),
                 colour = BRIEF_INK, linewidth = 0.6) +
    scale_colour_manual(values = COLS, guide = "none") +
    scale_x_continuous(breaks = seq_along(ORDER), labels = LABELS[ORDER],
                       limits = c(0.55, length(ORDER) + 0.45), expand = c(0, 0)) +
    scale_y_log10(breaks = c(0.01, 0.03, 0.1, 0.3, 1, 3, 10),
                  labels = c("0.01", "0.03", "0.1", "0.3", "1", "3", "10")) +
    labs(x = NULL, y = "Seconds per table (log scale)") +
    theme_brief(base_size = 9)
  save_brief_row(list(p1, p2), file.path(FIG, "loop_cost.png"), width = 6.5, height = 2.0,
                 widths = c(1, 1.2))
}

architecture()
detection_by_type(result)
loop_cost(result)
