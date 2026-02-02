# --- 1. INSTALACJA I BIBLIOTEKI ---
if(!require(glmnet)) install.packages("glmnet")
if(!require(nnet)) install.packages("nnet")
if(!require(lmtest)) install.packages("lmtest")
if(!require(Metrics)) install.packages("Metrics")

library(glmnet)
library(nnet)
library(lmtest)
library(Metrics)

# --- 2. PRZYGOTOWANIE DANYCH ---
data(mtcars) # Wczytanie zbioru 

# Podział na zmienne (X) i wynik (y - spalanie mpg)
y <- mtcars$mpg
X <- as.matrix(mtcars[, -1])

# Skalowanie 
X_scaled <- scale(X)

# Podział na treningowy i testowy (80% trening, 20% test)
set.seed(123)
train_idx <- sample(1:nrow(X), 0.8 * nrow(X))
X_train <- X_scaled[train_idx, ]
X_test <- X_scaled[-train_idx, ]
y_train <- y[train_idx]
y_test <- y[-train_idx]

# --- 3. MODELOWANIE ---

# A) Regresja Liniowa
train_df <- data.frame(mpg = y_train, X_train)
test_df <- data.frame(X_test)

model_lm <- lm(mpg ~ ., data = train_df)
pred_lm <- predict(model_lm, newdata = test_df)

# B) Regresja Ridge (alpha=0)
model_ridge <- cv.glmnet(X_train, y_train, alpha = 0)
pred_ridge <- predict(model_ridge, s = model_ridge$lambda.min, newx = X_test)

# C) Sieć Neuronowa
# size=5 (liczba neuronów), linout=TRUE (bo to regresja)
model_nn <- nnet(mpg ~ ., data = train_df, size = 5, linout = TRUE, trace = FALSE, maxit=500)
pred_nn <- predict(model_nn, newdata = test_df)

# Wyniki (RMSE - błąd średniokwadratowy)
cat("\n--- WYNIKI RMSE (Im mniej tym lepiej) ---\n")
cat("Liniowa:", rmse(y_test, pred_lm), "\n")
cat("Ridge:  ", rmse(y_test, pred_ridge), "\n")
cat("Sieć NN:", rmse(y_test, pred_nn), "\n")


# --- 4. WAŻNOŚĆ CECH W RIDGE ---
cat("\n--- WAŻNOŚĆ CECH (Ridge) ---\n")
print(coef(model_ridge, s = "lambda.min"))


# --- 5. ANALIZA RESZT ---
residuals <- y_test - pred_lm

# Test Shapiro-Wilka (Normalność)
cat("\n--- Test Shapiro-Wilka (p > 0.05 oznacza normlaność) ---\n")
print(shapiro.test(residuals))

# Test Durbin-Watsona (Autokorelacja)
cat("\n--- Test Durbin-Watsona (Szukamy wartości blisko 2) ---\n")
print(dwtest(model_lm))

# Wykresy
par(mfrow=c(1,2)) # Dwa wykresy obok siebie
hist(residuals, main="Histogram Reszt", col="gray")
plot(pred_lm, residuals, main="Reszty vs Predykcje", pch=19)
abline(h=0, col="red")

# --- 6. EKSPORT DANYCH DO KNIME ---
write.csv(mtcars, "dane_do_knime.csv", row.names = FALSE)
cat("\nPlik 'dane_do_knime.csv' został zapisany w Dokumentach (lub folderze roboczym)!\n")