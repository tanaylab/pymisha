# The old scripts themselves on the frozen genome: umi4cPackage's gtrack.create_redb_tracks and the
# Perl scripts it calls. usage: Rscript run_old_scripts.R <umi4cpackage source> <frozen dir> <work dir>
args <- commandArgs(TRUE); pkg <- normalizePath(args[1]); frozen <- normalizePath(args[2])
dir.create(args[3]); work <- normalizePath(args[3])
library(misha)
lines <- readLines(file.path(frozen, "genome.fa.gz"))
heads <- grep("^>", lines); names <- sub("^>", "", lines[heads]); ends <- c(heads[-1] - 1, length(lines))
dir.create(file.path(work, "fa"))
files <- file.path(work, "fa", paste0(names, ".fa"))
for (i in seq_along(heads)) writeLines(lines[heads[i]:ends[i]], files[i])
writeLines(paste(sub("^chr", "", names), files, sep = "\t"), file.path(work, "chrom_key.txt"))
root <- file.path(work, "db")
gdb.create(root, files); gsetroot(root)
stopifnot(identical(as.character(gintervals.all()$chrom), names))
bg <- file.path(work, "mapab.bedgraph"); writeLines(readLines(file.path(frozen, "mapab.bedgraph.gz")), bg)
gtrack.import("mapab", "mappability", bg, 10)

env <- new.env(parent = globalenv())
for (f in list.files(file.path(pkg, "R"), "[.][rR]$", full.names = TRUE)) sys.source(f, env)
env$system.file <- function(dir, package) file.path(pkg, "inst", dir)
env$.misha <- misha:::.misha
if (is.null(env$.misha$ALLGENOME)) env$.misha <- list(ALLGENOME = misha:::.misha$ALLGENOME)
conf <- file.path(work, "redb.conf"); redb <- file.path(work, "redb")
writeLines(c("TG3C.mapab_track=mapab", paste0("TG3C.re_workdir=", redb),
             paste0("TG3C.chrom_seq_key=", file.path(work, "chrom_key.txt"))), conf)
for (re_seq in c("GATC", "AAGCTT")) env$gtrack.create_redb_tracks(re_seq, conf)
print(gtrack.ls())
# the tracks as text: every interval and value
for (t in gtrack.ls("^redb")) {
    x <- gextract(t, gintervals.all(), iterator = t, colnames = "value")
    write.table(x[, c("chrom", "start", "end", "value")], file.path(redb, paste0(t, ".track.tsv")),
                sep = "\t", quote = FALSE, row.names = FALSE)
}
