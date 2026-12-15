# Extra figure for the technical report, built from the committed real-model runs in
# docs/results/comparison_runs.csv. One tile per (auditor, table): planted issues found out of
# planted, false alarms, or the failure kind when the run produced no valid report.
# Run from the repository root:  Rscript docs/brief/make_report_figures.R

args <- commandArgs(trailingOnly = FALSE)
HERE <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(HERE, "theme_brief.R"))
FIG <- file.path(HERE, "figures")
RES <- file.path(dirname(HERE), "results")
dir.create(FIG, showWarnings = FALSE)

runs <- read.csv(file.path(RES, "comparison_runs.csv"), stringsAsFactors = FALSE)
runs$valid <- as.logical(runs$valid)

AUD <- c(rules_baseline = "Rules baseline", pydantic_ai = "PydanticAI",
         autogen = "AutoGen", crewai = "CrewAI")
TAB <- c("low", "medium", "high", "none")
TABLAB <- c(low = "Low", medium = "Medium", high = "High", none = "Clean")

runs$aud  <- factor(AUD[runs$framework], levels = rev(AUD))
runs$sev  <- factor(TABLAB[runs$severity], levels = TABLAB[TAB])
runs$tier <- factor(ifelse(runs$tier == "structural", "Structural tier", "Semantic tier"),
                    levels = c("Structural tier", "Semantic tier"))
planted <- runs$tp + runs$fn

runs$state <- ifelse(!runs$valid, "Failed run",
              ifelse(planted == 0, ifelse(runs$fp == 0, "Clean, no alarms", "Clean, false alarms"),
              ifelse(runs$tp == planted, "Found all", ifelse(runs$tp == 0, "Found none", "Found some"))))
runs$state <- factor(runs$state, levels = c("Found all", "Found some", "Found none",
                                            "Clean, no alarms", "Clean, false alarms", "Failed run"))

fail_lab <- c(invalid_tool_call = "bad tool\ncall", empty_response = "empty\nreply")
runs$label <- ifelse(!runs$valid, paste0("failed\n", fail_lab[runs$error_kind]),
              ifelse(planted == 0, paste0(runs$fp, " FP"),
                     paste0(runs$tp, "/", planted, "\n", runs$fp, " FP")))

FILL <- c("Found all" = "#2f4b7c", "Found some" = "#7f97bd", "Found none" = "#d6dde8",
          "Clean, no alarms" = "#f2f2f2", "Clean, false alarms" = "#e7c48a",
          "Failed run" = "#a5543f")
INK <- c("Found all" = "white", "Found some" = "white", "Found none" = BRIEF_INK,
         "Clean, no alarms" = BRIEF_INK, "Clean, false alarms" = BRIEF_INK,
         "Failed run" = "white")

p <- ggplot(runs, aes(sev, aud)) +
  geom_tile(aes(fill = state), colour = "white", linewidth = 1.2) +
  geom_text(aes(label = label, colour = state), size = 2.55, lineheight = 0.9,
            family = BRIEF_FONT) +
  scale_fill_manual(values = FILL, name = NULL, drop = FALSE) +
  scale_colour_manual(values = INK, guide = "none") +
  facet_wrap(~tier) +
  labs(x = "Table (planted severity)", y = NULL) +
  theme_brief(grid = "none") +
  theme(legend.position = "bottom", legend.key.size = unit(9, "pt"),
        legend.text = element_text(size = 7.6), strip.text = element_text(face = "bold"),
        axis.line.x = element_blank(), panel.spacing = unit(14, "pt")) +
  guides(fill = guide_legend(nrow = 1))

save_brief(p, file.path(FIG, "real_runs.png"), width = 6.5, height = 2.75)
