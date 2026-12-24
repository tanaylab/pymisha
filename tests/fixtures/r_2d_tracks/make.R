# Builds the R-written 2D tracks of tests/test_track_rects_scoped_query.py with R misha
# (5.20.0 wrote the files here), on a copy of tests/testdb/trackdb/test (chr1 500000,
# chr2 300000, chrX 200000):
#   r_rects.track      disjoint rectangles of varied sizes on chr1-chr1, chr1-chr2 and
#                      chrX-chr1 (gtrack.2d.create: one quad tree per pair), per-pair files
#   r_rects_sub.track  the same rectangles through gtrack.2d.import with gmax.data.size = 20
#                      (quad trees in subtrees, 16 on chr1-chr1, objects on their borders), indexed
#   r_points_sub.track contacts on chr1-chr1, chr1-chr2 and chr2-chr2 through
#                      gtrack.2d.import_contacts with gmax.data.size = 30 (subtrees), per-pair
#   r_points.track     the same contacts in one quad tree per pair, indexed
#
#   Rscript make.R <copy of tests/testdb/trackdb/test> <out_dir> [misha_lib]
args <- commandArgs(TRUE)
db <- normalizePath(args[1])
out <- normalizePath(args[2])
if (length(args) > 2) library(misha, lib.loc = args[3]) else library(misha)
options(gmultitasking = FALSE)
gsetroot(db)
set.seed(60427)

# disjoint rectangles: a random k-d split of [0, cs1) x [0, cs2), each cell kept with
# probability 3/4 and shrunk by up to a third of its sides
disjoint_rects <- function(cs1, cs2, depth) {
    out <- list()
    split <- function(x1, y1, x2, y2, d) {
        w <- x2 - x1
        h <- y2 - y1
        if (w < 8 || h < 8 || d >= depth || (d > 3 && runif(1) < 0.05)) {
            if (runif(1) < 0.75) {
                a <- x1 + floor(runif(1) * w / 3)
                b <- x2 - floor(runif(1) * w / 3)
                c <- y1 + floor(runif(1) * h / 3)
                e <- y2 - floor(runif(1) * h / 3)
                if (a < b && c < e) out[[length(out) + 1]] <<- c(a, b, c, e)
            }
            return(invisible())
        }
        if (xor(w >= h, runif(1) < 0.2)) {
            s <- x1 + 1 + floor(runif(1) * (w - 1))
            split(x1, y1, s, y2, d + 1)
            split(s, y1, x2, y2, d + 1)
        } else {
            s <- y1 + 1 + floor(runif(1) * (h - 1))
            split(x1, y1, x2, s, d + 1)
            split(x1, s, x2, y2, d + 1)
        }
    }
    split(0, 0, cs1, cs2, 0)
    m <- do.call(rbind, out)
    data.frame(start1 = m[, 1], end1 = m[, 2], start2 = m[, 3], end2 = m[, 4])
}

sizes <- c(chr1 = 500000, chr2 = 300000, chrX = 200000)
rects <- do.call(rbind, lapply(list(c("chr1", "chr1", 10), c("chr1", "chr2", 9), c("chrX", "chr1", 8)), function(p) {
    r <- disjoint_rects(sizes[[p[1]]], sizes[[p[2]]], as.integer(p[3]))
    data.frame(chrom1 = p[1], start1 = r$start1, end1 = r$end1, chrom2 = p[2], start2 = r$start2, end2 = r$end2)
}))
rects$value <- round(rnorm(nrow(rects)), 4)
gtrack.2d.create("r_rects", "", rects[, 1:6], rects$value)
rf <- tempfile(fileext = ".tsv")
write.table(rects, rf, sep = "\t", quote = FALSE, row.names = FALSE)
withr::with_options(list(gmax.data.size = 20), gtrack.2d.import("r_rects_sub", "", rf))
gtrack.2d.convert_to_indexed("r_rects_sub", remove.old = TRUE)

contacts <- do.call(rbind, lapply(list(c("chr1", "chr1", 600), c("chr1", "chr2", 250), c("chr2", "chr2", 150)), function(p) {
    n <- as.integer(p[3])
    x <- floor(runif(n) * sizes[[p[1]]])
    y <- if (p[1] == p[2]) pmin(pmax(x + round(rnorm(n, 0, 20000)), 0), sizes[[p[2]]] - 1) else floor(runif(n) * sizes[[p[2]]])
    data.frame(chrom1 = p[1], start1 = x, end1 = x + 1, chrom2 = p[2], start2 = y, end2 = y + 1, count = round(runif(n), 4))
}))
cf <- tempfile(fileext = ".tsv")
write.table(contacts, cf, sep = "\t", quote = FALSE, row.names = FALSE)
withr::with_options(list(gmax.data.size = 30), gtrack.2d.import_contacts("r_points_sub", "", cf))
gtrack.2d.import_contacts("r_points", "", cf)
gtrack.2d.convert_to_indexed("r_points", remove.old = TRUE)

for (track in c("r_rects", "r_rects_sub", "r_points_sub", "r_points")) {
    gtrack.attr.set(track, "created.user", "")   # an empty value removes the attribute
    src <- file.path(db, "tracks", paste0(track, ".track"))
    dst <- file.path(out, paste0(track, ".track"))
    unlink(dst, recursive = TRUE)
    dir.create(dst)
    file.copy(list.files(src, full.names = TRUE, all.files = TRUE, no.. = TRUE), dst)
}
cat(nrow(rects), "rectangles,", nrow(contacts), "contacts\n")
