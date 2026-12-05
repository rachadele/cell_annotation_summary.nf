# Paths outside the repo: environment variable if set, else config/paths.env.
# Usage: source(file.path(script_dir(), "paths_config.R")); path_cfg("WORKSPACE")
REPO_ROOT <- normalizePath(file.path(dirname(normalizePath(sys.frame(1)$ofile)), ".."))
path_cfg <- function(key) {
  v <- Sys.getenv(key, "")
  if (nzchar(v)) return(v)
  lines <- readLines(file.path(REPO_ROOT, "config", "paths.env"))
  lines <- lines[nzchar(lines) & !startsWith(lines, "#")]
  kv <- strsplit(lines, "=", fixed = TRUE)
  vals <- setNames(vapply(kv, function(x) paste(x[-1], collapse = "="), ""), vapply(kv, `[`, "", 1))
  vals[[key]]
}
