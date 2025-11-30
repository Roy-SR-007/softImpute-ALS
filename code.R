############################################################
## Comparison of softImpute and softImpute-ALS
## on the Netflix dataset
## STAT 616 Report
############################################################


############################################################
## 0. Setup
############################################################
set.seed(123)

library(softImpute)
library(Matrix)
library(dplyr)
library(data.table)
library(ggplot2)

############################################################
## 1. Read Netflix Kaggle combined_data files
############################################################
read_netflix_fast <- function(fpath) {
  dt <- fread(
    fpath,
    header = FALSE,
    col.names = "line",
    sep = "\n",
    showProgress = TRUE
  )
  
  # Mark movie-header vs rating lines
  dt[, is_movie := grepl(":", line, fixed = TRUE)]
  
  # Assign movie_id on header lines
  dt[is_movie == TRUE,  movie_id := as.integer(sub(":", "", line))]
  dt[is_movie == FALSE, movie_id := NA_integer_]
  
  # Carry movie_id downward to ratings
  dt[, movie_id := nafill(movie_id, type = "locf")]
  
  # Keep only rating rows
  dt_r <- dt[is_movie == FALSE]
  
  # Split "user,rating,date"
  parts <- tstrsplit(dt_r$line, ",", fixed = TRUE)
  
  out <- data.table(
    user   = as.integer(parts[[1]]),
    movie  = dt_r$movie_id,
    rating = as.integer(parts[[2]])
  )
  
  out[]
}


data_dir <- "~/Docs/FALL '25/STAT 616/Report/Netflix_data"  # change me
files    <- file.path(data_dir, paste0("combined_data_", 1:4, ".txt"))
ratings_list <- lapply(files, read_netflix_fast)
ratings_raw  <- dplyr::bind_rows(ratings_list)

cat("Loaded", nrow(ratings_raw), "ratings\n")




############################################################
## 2. Load probe.txt as *test set*
############################################################
read_probe_fast <- function(fpath) {
  dt <- fread(
    fpath,
    header = FALSE,
    col.names = "line",
    sep = "\n",
    showProgress = TRUE
  )
  
  dt[, is_movie := grepl(":", line, fixed = TRUE)]
  
  dt[is_movie == TRUE,  movie_id := as.integer(sub(":", "", line))]
  dt[is_movie == FALSE, movie_id := NA_integer_]
  
  dt[, movie_id := nafill(movie_id, type = "locf")]
  
  # Probe user lines only
  dt_users <- dt[is_movie == FALSE]
  
  data.table(
    user  = as.integer(dt_users$line),
    movie = dt_users$movie_id
  )
}


probe_path <- file.path(data_dir, "probe.txt")
probe_raw  <- read_probe_fast(probe_path)
cat("Probe pairs:", nrow(probe_raw), "\n")


############################################################
## 3. Create training set by removing probe entries (FAST)
############################################################
setDT(ratings_raw)
setDT(probe_raw)        # probe_raw has user, movie, rating

############################################################
## 4. Attach ratings to probe, build train/test
############################################################

# Keys on (movie, user)
setkey(ratings_raw, movie, user)
setkey(probe_raw,   movie, user)

# Probe with true ratings (test set)
probe_labeled <- ratings_raw[probe_raw, on = .(movie, user), nomatch = 0]
cat("Probe pairs with ratings:", nrow(probe_labeled), "\n")

# Training = all ratings not in probe
train_raw <- ratings_raw[!probe_labeled, on = .(movie, user)]
cat("Training ratings:", nrow(train_raw), "\n")


############################################################
## 5. Helper: build a subset & dense train matrix ----
############################################################

build_subset <- function(train_full, probe_labeled,
                         max_users = 3000, max_movies = 1500) {
  # most active users & movies in training
  user_counts  <- train_full[, .N, by = user][order(-N)]
  movie_counts <- train_full[, .N, by = movie][order(-N)]
  
  keep_users  <- user_counts$user[1:min(max_users, nrow(user_counts))]
  keep_movies <- movie_counts$movie[1:min(max_movies, nrow(movie_counts))]
  
  train_sub <- train_full[
    user %in% keep_users & movie %in% keep_movies
  ]
  
  probe_sub <- probe_labeled[
    user %in% keep_users & movie %in% keep_movies
  ]
  
  cat(sprintf("Subset: %d train ratings, %d probe ratings\n",
              nrow(train_sub), nrow(probe_sub)))
  
  all_users_sub  <- sort(unique(c(train_sub$user,  probe_sub$user)))
  all_movies_sub <- sort(unique(c(train_sub$movie, probe_sub$movie)))
  
  train_sub[, u := match(user,  all_users_sub)]
  train_sub[, m := match(movie, all_movies_sub)]
  probe_sub[, u := match(user,  all_users_sub)]
  probe_sub[, m := match(movie, all_movies_sub)]
  
  m_dim <- length(all_users_sub)
  n_dim <- length(all_movies_sub)
  cat("Subset matrix dims:", m_dim, "x", n_dim, "\n")
  
  X_sparse <- sparseMatrix(
    i    = train_sub$u,
    j    = train_sub$m,
    x    = train_sub$rating,
    dims = c(m_dim, n_dim)
  )
  
  # dense with NAs for softImpute
  X_dense <- as.matrix(X_sparse)
  X_dense[X_dense == 0] <- NA_real_
  
  list(
    X_sparse   = X_sparse,
    X_dense    = X_dense,
    probe_sub  = probe_sub,
    m_dim      = m_dim,
    n_dim      = n_dim
  )
}

############################################################
## 6. Helper: evaluate softImpute + softImpute-ALS ----
############################################################

eval_methods <- function(X_dense, X_sparse, probe_sub,
                         rank_max, lambda) {
  # runtimes & RMSE for softImpute (SVD) and softImpute-ALS
  rmse <- function(pred, truth) sqrt(mean((pred - truth)^2))
  
  ## softImpute (SVD)
  t_soft <- system.time(
    fit_soft <- softImpute(
      X_dense,
      rank.max = rank_max,
      lambda   = lambda,
      type     = "svd",
      maxit    = 200,
      thresh   = 1e-4
    )
  )
  Xhat_soft <- complete(X_dense, fit_soft)
  pred_soft <- Xhat_soft[cbind(probe_sub$u, probe_sub$m)]
  rmse_soft <- rmse(pred_soft, probe_sub$rating)
  
  ## softImpute-ALS
  t_als <- system.time(
    fit_als <- softImpute(
      X_dense,
      rank.max = rank_max,
      lambda   = lambda,
      type     = "als",
      maxit    = 200,
      thresh   = 1e-4
    )
  )
  Xhat_als <- complete(X_dense, fit_als)
  pred_als <- Xhat_als[cbind(probe_sub$u, probe_sub$m)]
  rmse_als <- rmse(pred_als, probe_sub$rating)
  
  list(
    time_soft   = t_soft["elapsed"],
    time_si_als = t_als["elapsed"],
    rmse_soft   = rmse_soft,
    rmse_si_als = rmse_als,
    Xhat_soft   = Xhat_soft,
    Xhat_si_als = Xhat_als
  )
}

############################################################
## 7. Build a baseline subset ----
############################################################

## You can tweak these to match your machine
max_users_base  <- 3000
max_movies_base <- 1500

train_full = train_raw

base <- build_subset(train_full, probe_labeled,
                     max_users = max_users_base,
                     max_movies = max_movies_base)

X_sparse_base <- base$X_sparse
X_dense_base  <- base$X_dense
probe_sub_base <- base$probe_sub

lambda0_base <- lambda0(X_sparse_base)
cat("lambda0 (base subset):", lambda0_base, "\n")

############################################################
## 8. Experiments over rank ----
############################################################

rank_grid   <- c(25, 50, 75, 100)
lambda_rank <- 0.5 * lambda0_base   # fix lambda, vary rank

res_rank <- lapply(rank_grid, function(rk) {
  cat("Rank experiment: rank =", rk, "\n")
  out <- eval_methods(X_dense_base, X_sparse_base,
                      probe_sub_base, rank_max = rk,
                      lambda = lambda_rank)
  data.table(
    rank        = rk,
    lambda      = lambda_rank,
    time_soft   = as.numeric(out$time_soft),
    time_si_als = as.numeric(out$time_si_als),
    rmse_soft   = out$rmse_soft,
    rmse_si_als = out$rmse_si_als
  )
})
res_rank <- rbindlist(res_rank)

## Plots: runtime vs rank, RMSE vs rank
p_runtime_rank <- ggplot(res_rank, aes(x = rank)) +
  geom_line(aes(y = time_soft,   color = "softImpute"), linewidth = 1) +
  geom_point(aes(y = time_soft,   color = "softImpute"), size = 2) +
  geom_line(aes(y = time_si_als, color = "softImpute-ALS"), linewidth = 1) +
  geom_point(aes(y = time_si_als, color = "softImpute-ALS"), size = 2) +
  labs(
    title = "Runtime vs Rank",
    y = "Time (sec)",
    x = "Rank"
  ) +
  theme_minimal() +
  theme(
    legend.title = element_blank(),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank()
  )


p_rmse_rank <- ggplot(res_rank, aes(x = rank)) +
  geom_line(aes(y = rmse_soft,   color = "softImpute"), linewidth = 1) +
  geom_point(aes(y = rmse_soft,   color = "softImpute"), size = 2) +
  geom_line(aes(y = rmse_si_als, color = "softImpute-ALS"), linewidth = 1) +
  geom_point(aes(y = rmse_si_als, color = "softImpute-ALS"), size = 2) +
  labs(
    title = "RMSE vs Rank (Probe subset)",
    y = "RMSE",
    x = "Rank"
  ) +
  theme_minimal() +
  theme(
    legend.title = element_blank(),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank()
  )

ggsave(
  filename = "runtime_vs_rank.png",
  plot     = p_runtime_rank,
  width    = 8,
  height   = 5,
  dpi      = 300,
  units    = "in"
)

ggsave(
  filename = "rmse_vs_rank.png",
  plot     = p_rmse_rank,
  width    = 8,
  height   = 5,
  dpi      = 300,
  units    = "in"
)


############################################################
## 9. Experiments over lambda ----
############################################################

lambda_mult <- c(0.25, 0.5, 1, 2)
lambda_grid <- lambda_mult * lambda0_base
rank_lambda <- 30   # fix rank, vary lambda

res_lambda <- lapply(lambda_grid, function(lmb) {
  cat("Lambda experiment: lambda =", lmb, "\n")
  out <- eval_methods(X_dense_base, X_sparse_base,
                      probe_sub_base, rank_max = rank_lambda,
                      lambda = lmb)
  data.table(
    rank        = rank_lambda,
    lambda      = lmb,
    time_soft   = as.numeric(out$time_soft),
    time_si_als = as.numeric(out$time_si_als),
    rmse_soft   = out$rmse_soft,
    rmse_si_als = out$rmse_si_als
  )
})
res_lambda <- rbindlist(res_lambda)

p_runtime_lambda = ggplot(res_lambda, aes(x = lambda)) +
  geom_line(aes(y = time_soft,   color = "softImpute")) +
  geom_point(aes(y = time_soft,   color = "softImpute")) +
  geom_line(aes(y = time_si_als, color = "softImpute-ALS")) +
  geom_point(aes(y = time_si_als, color = "softImpute-ALS")) +
  labs(title = "Runtime vs Lambda", y = "Time (sec)", x = "Lambda") +
  theme_minimal() +
  theme(
    legend.title = element_blank(),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank()
  )

p_rmse_lambda = ggplot(res_lambda, aes(x = lambda)) +
  geom_line(aes(y = log(rmse_soft),   color = "softImpute"),
            linetype = "dashed") +
  geom_point(aes(y = log(rmse_soft),   color = "softImpute"),
             shape = 17, size = 3) +
  geom_line(aes(y = log(rmse_si_als), color = "softImpute-ALS"),
            linetype = "dashed") +
  geom_point(aes(y = log(rmse_si_als), color = "softImpute-ALS")) +
  labs(title = "RMSE vs Lambda (Probe subset)", y = "RMSE", x = "Lambda") +
  theme_minimal() +
  theme(
    legend.title = element_blank(),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank()
  )

ggsave(
  filename = "runtime_vs_lambda.png",
  plot     = p_runtime_lambda,
  width    = 8,
  height   = 5,
  dpi      = 300,
  units    = "in"
)

ggsave(
  filename = "rmse_vs_lambda.png",
  plot     = p_rmse_lambda,
  width    = 8,
  height   = 5,
  dpi      = 300,
  units    = "in"
)

############################################################
## 10. Experiments over subset size ----
############################################################

subset_sizes <- list(
  list(max_users = 1500, max_movies = 800),
  list(max_users = 2500, max_movies = 1200),
  list(max_users = 3500, max_movies = 1800)
)

rank_size   <- 30
lambda_mult_size <- 0.5   # lambda = 0.5 * lambda0 for *each* subset

res_size <- list()

for (ss in subset_sizes) {
  cat("Subset size experiment: users =", ss$max_users,
      "movies =", ss$max_movies, "\n")
  sub <- build_subset(train_full, probe_labeled,
                      max_users = ss$max_users,
                      max_movies = ss$max_movies)
  Xs <- sub$X_sparse
  Xd <- sub$X_dense
  probe_sub <- sub$probe_sub
  
  lam0 <- lambda0(Xs)
  lam  <- lambda_mult_size * lam0
  
  out <- eval_methods(Xd, Xs, probe_sub,
                      rank_max = rank_size,
                      lambda = lam)
  
  res_size[[length(res_size) + 1]] <-
    data.table(
      max_users   = ss$max_users,
      max_movies  = ss$max_movies,
      dim_product = sub$m_dim * sub$n_dim,
      lambda0     = lam0,
      lambda      = lam,
      time_soft   = as.numeric(out$time_soft),
      time_si_als = as.numeric(out$time_si_als),
      rmse_soft   = out$rmse_soft,
      rmse_si_als = out$rmse_si_als
    )
}

res_size <- rbindlist(res_size)

p_runtime_subset = ggplot(res_size, aes(x = dim_product)) +
  geom_line(aes(y = time_soft,   color = "softImpute")) +
  geom_point(aes(y = time_soft,   color = "softImpute")) +
  geom_line(aes(y = time_si_als, color = "softImpute-ALS")) +
  geom_point(aes(y = time_si_als, color = "softImpute-ALS")) +
  labs(title = "Runtime vs Subset Size",
       x = "m * n (subset size)", y = "Time (sec)") +
  theme_minimal() +
  theme(
    legend.title = element_blank(),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank()
  )

p_rmse_subset = ggplot(res_size, aes(x = dim_product)) +
  geom_line(aes(y = rmse_soft,   color = "softImpute")) +
  geom_point(aes(y = rmse_soft,   color = "softImpute")) +
  geom_line(aes(y = rmse_si_als, color = "softImpute-ALS")) +
  geom_point(aes(y = rmse_si_als, color = "softImpute-ALS")) +
  labs(title = "RMSE vs Subset Size",
       x = "m * n (subset size)", y = "RMSE") +
  theme_minimal() +
  theme(
    legend.title = element_blank(),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank()
  )

ggsave(
  filename = "runtime_vs_subset.png",
  plot     = p_runtime_subset,
  width    = 8,
  height   = 5,
  dpi      = 300,
  units    = "in"
)

ggsave(
  filename = "rmse_vs_subset.png",
  plot     = p_rmse_subset,
  width    = 8,
  height   = 5,
  dpi      = 300,
  units    = "in"
)

############################################################
## 11. Simple "training curve" (RMSE vs max iterations) ----
############################################################
## NOTE: this reruns softImpute with varying maxit, starting from scratch.
##       It's an approximation of RMSE vs iteration, not exact per-iteration
##       trace of a single run.

iter_grid <- c(5, 10, 20, 40, 80, 160)
rank_traincurve <- 30
lambda_traincurve <- 0.5 * lambda0_base

rmse_iter_soft   <- numeric(length(iter_grid))
rmse_iter_si_als <- numeric(length(iter_grid))

rmse_fn <- function(X_hat, probe_sub) {
  pred <- X_hat[cbind(probe_sub$u, probe_sub$m)]
  sqrt(mean((pred - probe_sub$rating)^2))
}

for (k in seq_along(iter_grid)) {
  it <- iter_grid[k]
  cat("Training curve, maxit =", it, "\n")
  
  fit_soft_it <- softImpute(
    X_dense_base,
    rank.max = rank_traincurve,
    lambda   = lambda_traincurve,
    type     = "svd",
    maxit    = it,
    thresh   = 1e-3
  )
  Xhat_soft_it <- complete(X_dense_base, fit_soft_it)
  rmse_iter_soft[k] <- rmse_fn(Xhat_soft_it, probe_sub_base)
  
  fit_si_als_it <- softImpute(
    X_dense_base,
    rank.max = rank_traincurve,
    lambda   = lambda_traincurve,
    type     = "als",
    maxit    = it,
    thresh   = 1e-3
  )
  Xhat_si_als_it <- complete(X_dense_base, fit_si_als_it)
  rmse_iter_si_als[k] <- rmse_fn(Xhat_si_als_it, probe_sub_base)
}

df_iter <- data.frame(
  iterations    = iter_grid[3:6],
  rmse_soft     = rmse_iter_soft[3:6],
  rmse_si_als   = rmse_iter_si_als[3:6]
)

rmse_vs_iter = ggplot(df_iter, aes(x = iterations)) +
  geom_line(aes(y = rmse_soft,   color = "softImpute")) +
  geom_point(aes(y = rmse_soft,   color = "softImpute")) +
  geom_line(aes(y = rmse_si_als, color = "softImpute-ALS")) +
  geom_point(aes(y = rmse_si_als, color = "softImpute-ALS")) +
  labs(title = "Approximate RMSE vs max iterations",
       x = "maximum iterations", y = "RMSE") +
  theme(
    legend.title = element_blank(),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank()
  )

ggsave(
  filename = "rmse_vs_iter.png",
  plot     = rmse_vs_iter,
  width    = 8,
  height   = 5,
  dpi      = 300,
  units    = "in"
)

############################################################
## 12. Heatmaps (original vs reconstructed) ----
############################################################

k_rows <- min(100, nrow(X_dense_base))
k_cols <- min(100, ncol(X_dense_base))

rows_vis <- 1:k_rows
cols_vis <- 1:k_cols

# Re-fit at some "reasonable" settings to get Xhat_soft, Xhat_si_als
rank_heat   <- 30
lambda_heat <- 0.5 * lambda0_base

heat_fit <- eval_methods(
  X_dense_base, X_sparse_base, probe_sub_base,
  rank_max = rank_heat, lambda = lambda_heat
)

Xhat_soft_heat   <- heat_fit$Xhat_soft
Xhat_si_als_heat <- heat_fit$Xhat_si_als

orig_block <- X_dense_base[rows_vis, cols_vis]
soft_block <- Xhat_soft_heat[rows_vis, cols_vis]
als_block  <- Xhat_si_als_heat[rows_vis, cols_vis]

orig_vis <- orig_block
orig_vis[is.na(orig_vis)] <- 0

png("heatmap_true_estimated.png",
    width  = 8,      # in inches
    height = 5,      # in inches
    units  = "in",
    res    = 300)    # dpi resolution

par(mfrow = c(1, 3), mar = c(2, 2, 3, 2))

image(
  t(orig_vis[nrow(orig_vis):1, ]),
  main = "Original",
  axes = FALSE
)

image(
  t(soft_block[nrow(soft_block):1, ]),
  main = "softImpute",
  axes = FALSE
)

image(
  t(als_block[nrow(als_block):1, ]),
  main = "softImpute-ALS",
  axes = FALSE
)

par(mfrow = c(1, 1))

dev.off()