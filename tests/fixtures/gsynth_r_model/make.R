# Builds the R gsynth models of tests/test_gsynth_r_model.py with R misha (5.20.0), on a copy of
# the test database (tests/testdb/trackdb/test):
#   m1.rds          gsynth.train on dense_track (5 breaks, the last two bins merged) and
#                   sparse_track (2 bins), k = 3, iterator 200, min_obs 2000 (2 sparse bins),
#                   the marginal prior; saveRDS (gzip)
#   m2.rds          gsynth.train unstratified, k = 2, iterator 1000, the uniform prior,
#                   pseudocount 0.5; saveRDS(compress = "xz")
#   m2_track_iterator.rds  m2 with a track name for its iterator, which gsynth.save does not save
#   m1.gsm, m2.gsm  gsynth.save of each
#   score_m1.tsv,   gsynth.score of each over the genome (resolution 1000), as gextract gives it
#   score_m2.tsv
#
#   Rscript make.R <test_db> <out_dir> [misha_lib]
args <- commandArgs(TRUE)
src <- normalizePath(args[1])
out <- normalizePath(args[2])
if (length(args) > 2) library(misha, lib.loc = args[3]) else library(misha)
options(gmultitasking = FALSE)

td <- tempfile()
dir.create(td)
file.copy(src, td, recursive = TRUE)
gsetroot(file.path(td, basename(src)))

m1 <- gsynth.train(
    list(expr = "dense_track", breaks = c(0, 0.05, 0.1, 0.2, 0.4, 2),
         bin_merge = list(list(from = 0.4, to = c(0.2, 0.4)))),
    list(expr = "sparse_track", breaks = c(-1, 0.5, 5)),
    iterator = 200, k = 3, min_obs = 2000
)
m2 <- gsynth.train(k = 2, iterator = 1000, prior = "uniform", pseudocount = 0.5)

saveRDS(m1, file.path(out, "m1.rds"))
saveRDS(m2, file.path(out, "m2.rds"), compress = "xz")
m3 <- m2
m3$iterator <- "dense_track"
saveRDS(m3, file.path(out, "m2_track_iterator.rds"))
for (name in c("m1", "m2")) {
    m <- get(name)
    gsynth.save(m, file.path(out, paste0(name, ".gsm")))
    gsynth.score(m, paste0("score_", name), resolution = 1000)
    v <- gextract(paste0("score_", name), gintervals.all(), iterator = 1000, colnames = "score")
    write.table(v[, c("chrom", "start", "end", "score")], file.path(out, paste0("score_", name, ".tsv")),
                sep = "\t", quote = FALSE, row.names = FALSE)
}
unlink(td, recursive = TRUE)
