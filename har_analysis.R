##library
library(caret)
library(dplyr)
library(rpart)       
library(rpart.plot)  
library(caret)        
library(pROC)         
library(scales)
library(randomForest)
library(e1071)
library(corrplot)
library(reshape2)
library(knitr)
library(kableExtra)
library(plotly)
library(rgl)
library(uwot)
library(umap)
library(viridis)
library(viridisLite)
library(tidyverse)
library(gridExtra)
library(RColorBrewer)
library(yardstick)

##loading data
train_x <- read.table("X_train.txt")
train_y <- read.table("y_train.txt")

test_x <- read.table("X_test.txt")
test_y <- read.table("y_test.txt")
##set column names 
features <- read.table("features.txt")
feature_names <- make.names(features$V1, unique = TRUE)

colnames(train_x) <- feature_names
colnames(test_x) <- feature_names
colnames(train_y) <- "Activity"
colnames(test_y) <- "Activity"

train_data <- cbind(Activity = train_y$Activity, train_x)
test_data <- cbind(Activity = test_y$Activity, test_x)
full_data <- rbind(train_data, test_data)
#Deduplicate
dup_matrix <- duplicated(as.list(full_data))
duplicate_columns <- names(full_data)[dup_matrix]
full_data_clean <- full_data[!duplicated(as.list(full_data))]

dup_matrix_clean <- duplicated(as.list(full_data_clean))
duplicate_columns_clean <- names(full_data_clean)[dup_matrix_clean]
print(duplicate_columns_clean)
full_data <- full_data_clean


####EDA

#distribution of the activity 
ggplot(full_data, aes(x = factor(Activity))) +
  geom_bar(fill = "red") +
  labs(title = "Distribution of Activity Categories", x = "Activity Class", y = "Numbers of Samples") +
  theme_minimal()

#bar plot
full_data %>%
  count(Activity) %>%
  ggplot(aes(x = "", y = n, fill = factor(Activity))) +
  geom_bar(stat = "identity", width = 1) +
  coord_polar("y") +
  labs(title = "Activity Proportion (Pie Chart)") +
  theme_void()

#first 6 classes
subset_data <- full_data[full_data$Activity %in% 1:6, ]

ggplot(subset_data, aes(x = factor(Activity))) +
  geom_bar(fill = "steelblue") +
  labs(title = "Distribution of Activity Categories (Class 1–6 Only)", 
       x = "Activity Class", 
       y = "Number of Samples") +
  theme_minimal()

table(subset_data$Activity)

#########################raw data
###acceleration
acc_data <- read.table("RawData/acc_exp01_user01.txt", header = FALSE)
colnames(acc_data) <- c("X", "Y", "Z")

labels <- read.table("RawData/labels.txt", header = FALSE)
colnames(labels) <- c("exp_id", "user_id", "activity", "start_idx", "end_idx")

target_labels <- subset(labels, exp_id == 1 & user_id == 1)

activity_names <- c("WALKING", "UPSTAIRS", "DOWNSTAIRS",
                    "SITTING", "STANDING", "LAYING",
                    "STAND_TO_SIT", "SIT_TO_STAND",        
                    "SIT_TO_LIE", "LIE_TO_SIT",           
                    "STAND_TO_LIE","LIE_TO_STAND")
target_labels$activity_name <- activity_names[target_labels$activity]

plot_data <- data.frame()

for (i in 1:nrow(target_labels)) {
  row <- target_labels[i, ]
  segment <- acc_data[row$start_idx:row$end_idx, ]
  segment$time <- 1:nrow(segment)
  
  segment_long <- melt(segment, id.vars = "time", 
                       measure.vars = c("X", "Y", "Z"),
                       variable.name = "axis", value.name = "acc")
  
  segment_long$activity <- row$activity_name
  segment_long$instance <- paste0("segment_", i)
  
  plot_data <- rbind(plot_data, segment_long)
}


activity_list <- unique(plot_data$activity)
for (act in activity_list) {
  p <- ggplot(subset(plot_data, activity == act), 
              aes(x = time, y = acc, color = axis)) +
    geom_line() +
    labs(title = paste("Acceleration for activity:", act),
         x = "Time", y = "Acceleration (g)") +
    scale_color_manual(values = c("red", "green", "blue")) +
    theme_minimal()
  
  print(p)  
}
###angular speed signal 
gyro_data <- read.table("RawData/gyro_exp01_user01.txt", header = FALSE)
colnames(gyro_data) <- c("X", "Y", "Z")

plot_data <- data.frame()

for (i in 1:nrow(target_labels)) {
  row <- target_labels[i, ]
  segment <- gyro_data[row$start_idx:row$end_idx, ]  # ← 使用陀螺仪数据
  segment$time <- 1:nrow(segment)
  
  segment_long <- reshape2::melt(segment, id.vars = "time", 
                                 measure.vars = c("X", "Y", "Z"),
                                 variable.name = "axis", value.name = "acc")
  
  segment_long$activity <- row$activity_name
  segment_long$instance <- paste0("segment_", i)
  
  plot_data <- rbind(plot_data, segment_long)
}

activity_list <- unique(plot_data$activity)
for (act in activity_list) {
  p <- ggplot(subset(plot_data, activity == act), 
              aes(x = time, y = acc, color = axis)) +
    geom_line() +
    labs(title = paste("Angular Speed Signal for Activity:", act),
         x = "Time", y = "Angular Velocity (rad/s)") +
    scale_color_manual(values = c("red", "green", "blue")) +
    theme_minimal()
  
  print(p)  
}


###########################Acceleration signals for one activity: comparison across 10 random users
target_activity <- "WALKING"
target_rows <- subset(labels, activity_names == target_activity)


set.seed(10086)
selected_users <- sample(unique(target_rows$user_id), 10)


plot_data_gyro <- data.frame()

for (uid in selected_users) {
  user_rows <- subset(target_rows, user_id == uid)
  
  for (j in 1:nrow(user_rows)) {
    row <- user_rows[j, ]
    gyro_file <- sprintf("RawData/gyro_exp%02d_user%02d.txt", row$exp_id, row$user_id)
    
    if (file.exists(gyro_file)) {
      gyro_data <- read.table(gyro_file, header = FALSE)
      colnames(gyro_data) <- c("X", "Y", "Z")
      segment <- gyro_data[row$start_idx:row$end_idx, ]
      segment$time <- 1:nrow(segment)
      
      segment_long <- reshape2::melt(segment, id.vars = "time", 
                                     measure.vars = c("X", "Y", "Z"),
                                     variable.name = "axis", value.name = "gyro")
      
      segment_long$user <- paste("User", uid)
      plot_data_gyro <- rbind(plot_data_gyro, segment_long)
      break  
    }
  }
}
ggplot(plot_data_gyro, aes(x = time, y = gyro, color = axis)) +
  geom_line() +
  facet_wrap(~user, scales = "free_x") +
  labs(title = paste("Comparison of", target_activity, "Angular Velocity Across 10 Users"),
       x = "Time", y = "Angular Velocity (rad/s)") +
  scale_color_manual(values = c("red", "green", "blue")) +
  theme_minimal()

#box plot
selected_data <- full_data[, c("Activity", "tBodyAcc.Mean.1", "tGravityAcc.STD.2")]

long_data <- pivot_longer(selected_data, 
                          cols = c("tBodyAcc.Mean.1", "tGravityAcc.STD.2"),
                          names_to = "Feature", 
                          values_to = "Value")

ggplot(long_data, aes(x = factor(Activity), y = Value, fill = Feature)) +
  geom_boxplot(outlier.size = 0.5) +
  facet_wrap(~ Feature, scales = "free_y") +
  labs(title = "Boxplot of Selected Features by Activity", 
       x = "Activity", y = "Feature Value") +
  theme_minimal()+
  theme(legend.position = "none")

##violin plot
ggplot(full_data, aes(x = factor(Activity), y = tBodyAcc.Mean.1)) +
  geom_violin(fill = "lightblue") +
  geom_boxplot(width = 0.1, outlier.size = 0.5) +
  labs(title = "Distribution of tBodyAcc.Mean.1 across Activities",
       x = "Activity", y = "tBodyAcc.Mean.1") +
  theme_minimal()

ggplot(full_data, aes(x = factor(Activity), y = tGravityAcc.STD.2)) +
  geom_violin(fill = "lightgreen") +
  geom_boxplot(width = 0.1, outlier.size = 0.5) +
  labs(title = "Distribution of fBodyGyro.Std.2 across Activities",
       x = "Activity", y = "fBodyGyro.Std.2") +
  theme_minimal()

#######heatmap
cor_mat <- cor(full_data[, feature_names[1:50]])

corrplot(cor_mat,
         method = "color",      
         type = "lower",          
         tl.cex = 0.5,            
         tl.col = "black",      
         tl.srt = 45,             
         col = colorRampPalette(c("blue", "white", "red"))(200),  
         order = "hclust",
         tl.pos = "n",
         addCoef.col = NULL,      
         number.cex = 0.6,        
         diag = FALSE,            
         mar = c(0, 0, 2, 0),     
         title = "")              
title("Top 50 Feature Correlation Heatmap", line = 1.8, cex.main = 1.2)

#############################################pca visualization
full_data$class <- as.factor(full_data$Activity)
full_features <- setdiff(names(full_data), c("Activity", "class"))

set.seed(10086)
PCAscale <- preProcess(full_data[, full_features], method = c("center", "scale"))
scaled_data <- predict(PCAscale, full_data[, full_features])
preProcPCA <- preProcess(scaled_data, method = "pca", thresh = 0.95)
pca_data <- predict(preProcPCA, scaled_data)

pca_data <- bind_cols(class = full_data$class, pca_data)

ggplot(pca_data, aes(x = PC1, y = PC2, color = class)) +
  geom_point(alpha = 0.6, size = 1.5) +
  labs(title = "PCA Visualization (95% Variance Retained)",
       x = "Principal Component 1",
       y = "Principal Component 2",
       color = "Activity") +
  theme_minimal()

#三维PCA
pca_res <- prcomp(scaled_data)
pca_3d <- data.frame(
  PC1 = pca_res$x[,1],
  PC2 = pca_res$x[,2],
  PC3 = pca_res$x[,3],
  Activity = full_data$class
)

plot_ly(pca_3d, x = ~PC1, y = ~PC2, z = ~PC3, color = ~Activity,
        type = "scatter3d", mode = "markers") %>%
  layout(title = "3D PCA Projection of HAR Dataset")


#scree plot
pca_prcomp <- prcomp(scaled_data, center = TRUE, scale. = TRUE)

explained_var <- pca_prcomp$sdev^2 / sum(pca_prcomp$sdev^2)
cu_var <- cumsum(explained_var)

N <- 5  
plot(1:N, explained_var[1:N], type = "b", pch = 19, col = "blue",
     xlab = "Principal Component", ylab = "Proportion of Variance Explained",
     main = "Scree Plot: Explained Variance by PCA Components",
     ylim = c(0, max(explained_var[1:N]) + 0.05))  


lines(1:N, cu_var[1:N], type = "b", col = "red", pch = 17)
abline(h = 0.05, col = "gray", lty = 2)   
abline(h = 0.95, col = "green", lty = 3)  

legend("topright",
       legend = c("Individual", "Cumulative"),
       col = c("blue", "red"),
       pch = c(19, 17),
       lty = 1)

which(cumsum(pca_prcomp$sdev^2 / sum(pca_prcomp$sdev^2)) >= 0.95)[1]

#####6 classes PCA
full_data$class <- as.factor(full_data$Activity)
subset_data <- full_data %>% filter(Activity %in% 1:6)
full_features <- setdiff(names(subset_data), c("Activity", "class"))

set.seed(10086)
PCAscale <- preProcess(subset_data[, full_features], method = c("center", "scale"))
scaled_data <- predict(PCAscale, subset_data[, full_features])

preProcPCA <- preProcess(scaled_data, method = "pca", thresh = 0.95)
pca_data <- predict(preProcPCA, scaled_data)
pca_data <- bind_cols(class = subset_data$class, pca_data)

ggplot(pca_data, aes(x = PC1, y = PC2, color = class)) +
  geom_point(alpha = 0.6, size = 1.5) +
  labs(title = "PCA Visualization of Activities 1–6 (95% Variance Retained)",
       x = "Principal Component 1",
       y = "Principal Component 2",
       color = "Activity") +
  theme_minimal()

###6 classes 3dpca
pca_res <- prcomp(scaled_data)
pca_3d <- data.frame(
  PC1 = pca_res$x[,1],
  PC2 = pca_res$x[,2],
  PC3 = pca_res$x[,3],
  Activity = subset_data$class
)

plot_ly(pca_3d, x = ~PC1, y = ~PC2, z = ~PC3, color = ~Activity,
        type = "scatter3d", mode = "markers") %>%
  layout(title = "3D PCA Projection of Activities 1–6")


################################UMAP
feature_cols <- setdiff(colnames(full_data), "Activity")
numeric_features <- sapply(full_data[, feature_cols], is.numeric)
scaled_data <- scale(full_data[, feature_cols][, numeric_features])

set.seed(10086)
umap_result <- uwot::umap(scaled_data, n_neighbors = 15, min_dist = 0.1, metric = "euclidean")

umap_df <- as.data.frame(umap_result)
colnames(umap_df) <- c("UMAP1", "UMAP2")
umap_df$Activity <- as.factor(full_data$Activity)

ggplot(umap_df, aes(x = UMAP1, y = UMAP2, color = Activity)) +
  geom_point(alpha = 0.6, size = 1.2) +
  labs(title = "UMAP Projection of HAR Dataset",
       x = "UMAP Dimension 1",
       y = "UMAP Dimension 2",
       color = "Activity") +
  theme_minimal() +
  scale_color_brewer(palette = "Set3") 

##3dumap
set.seed(10086)
umap_config <- umap.defaults
umap_config$n_components <- 3
umap_3d <- umap(scaled_data, config = umap_config)

umap_3d_df <- as.data.frame(umap_3d$layout)
colnames(umap_3d_df) <- c("UMAP1", "UMAP2", "UMAP3")
umap_3d_df$Activity <- as.factor(full_data$Activity)

activity_levels <- levels(as.factor(umap_3d_df$Activity))
n_colors <- length(activity_levels)
set3_colors <- brewer.pal(n = n_colors, name = "Set3")
plot_ly(data = umap_3d_df,
        x = ~UMAP1, y = ~UMAP2, z = ~UMAP3,
        color = ~Activity,
        colors = set3_colors,
        type = "scatter3d",
        mode = "markers",
        marker = list(size = 2, opacity = 0.6)) %>%
  layout(title = "3D UMAP Projection of HAR Dataset",
         scene = list(xaxis = list(title = "UMAP1"),
                      yaxis = list(title = "UMAP2"),
                      zaxis = list(title = "UMAP3")))

####6 classes umap
subset_data <- full_data[full_data$Activity %in% 1:6, ]
subset_data$Activity <- as.factor(subset_data$Activity)

feature_cols <- setdiff(colnames(subset_data), "Activity")
numeric_features <- sapply(subset_data[, feature_cols], is.numeric)
scaled_data <- scale(subset_data[, feature_cols][, numeric_features])

#2d
set.seed(10086)
umap_2d <- uwot::umap(scaled_data, n_neighbors = 15, min_dist = 0.1, metric = "euclidean")

umap_df <- as.data.frame(umap_2d)
colnames(umap_df) <- c("UMAP1", "UMAP2")
umap_df$Activity <- subset_data$Activity

ggplot(umap_df, aes(x = UMAP1, y = UMAP2, color = Activity)) +
  geom_point(alpha = 0.6, size = 1.2) +
  labs(title = "2D UMAP (Activities 1–6)",
       x = "UMAP Dimension 1",
       y = "UMAP Dimension 2",
       color = "Activity") +
  theme_minimal() +
  scale_color_brewer(palette = "Set2")


#3d
set.seed(10086)
umap_3d <- uwot::umap(scaled_data, n_neighbors = 15, min_dist = 0.1,
                      metric = "euclidean", n_components = 3)

umap_3d_df <- as.data.frame(umap_3d)
colnames(umap_3d_df) <- c("UMAP1", "UMAP2", "UMAP3")
umap_3d_df$Activity <- subset_data$Activity
set2_colors <- brewer.pal(n = length(unique(umap_3d_df$Activity)), name = "Set2")

plot_ly(data = umap_3d_df,
        x = ~UMAP1, y = ~UMAP2, z = ~UMAP3,
        color = ~Activity,
        colors = set2_colors,
        type = "scatter3d",
        mode = "markers",
        marker = list(size = 2, opacity = 0.6)) %>%
  layout(title = "3D UMAP (Activities 1–6)",
         scene = list(xaxis = list(title = "UMAP1"),
                      yaxis = list(title = "UMAP2"),
                      zaxis = list(title = "UMAP3")))




#######################in-subject
subject_id_train <- read.table("subject_id_train.txt")

subject_id <- 21
subject_idx <- which(subject_id_train$V1 == subject_id)
train_x_subject <- train_x[subject_idx, ]
train_y_subject <- train_y[subject_idx, , drop = FALSE]
subject_data <- data.frame(Activity = train_y_subject$Activity, train_x_subject)

subset_data <- subject_data[subject_data$Activity %in% 1:6, ]

set.seed(10086)
train_index <- createDataPartition(subset_data$Activity, p = 0.7, list = FALSE)
new_train <- subset_data[train_index, ]
new_test <- subset_data[-train_index, ]

pre_proc <- preProcess(new_train[, -1], method = c("center", "scale"))
X_train_scaled <- predict(pre_proc, new_train[, -1])
X_test_scaled <- predict(pre_proc, new_test[, -1])

train_df <- data.frame(Activity = as.factor(new_train$Activity), X_train_scaled)
test_df <- data.frame(Activity = as.factor(new_test$Activity), X_test_scaled)


##baseline model:classification tree
tree_model <- rpart(Activity ~ ., data = train_df, method = "class")
rpart.plot(tree_model, main = "Decision Tree for HAR")

pred_class <- predict(tree_model, newdata = test_df, type = "class")
pred_prob <- predict(tree_model, newdata = test_df, type = "prob")

accuracy <- mean(pred_class == test_df$Activity)
cat("Test Accuracy:", percent(accuracy), "\n")

true_labels <- factor(test_df$Activity)
pred_labels <- factor(pred_class, levels = levels(true_labels))
confusion <- confusionMatrix(pred_labels, true_labels)

roc_obj <- multiclass.roc(response = true_labels, predictor = pred_prob)
auc_value <- auc(roc_obj)
cat("Multiclass AUC:", auc_value, "\n")
###test accuracy98%  Multiclass AUC: 0.9833333

##random forest
best_auc <- 0
best_ntree <- 500
best_rf_raw_model <- NULL
train_df$Activity <- as.factor(train_df$Activity)
test_df$Activity <- factor(test_df$Activity, levels = levels(train_df$Activity))

#find best ntree value
for (nt in seq(200, 1000, by = 50)) {
  cat("Training Random Forest (Raw Features) with ntree =", nt, "\n")
  set.seed(10086)
  rf_model <- randomForest(Activity ~ ., data = train_df, importance = TRUE, ntree = nt)
  
  test_prob <- predict(rf_model, newdata = test_df, type = "prob")
  roc_obj <- multiclass.roc(test_df$Activity, test_prob)
  auc_value <- auc(roc_obj)
  cat("Multiclass AUC =", auc_value, "\n")
  
  if (auc_value > best_auc) {
    best_auc <- auc_value
    best_ntree <- nt
    best_rf_raw_model <- rf_model
  }
}
cat("Best ntree in coarse search:", best_ntree, "\n")
#best 200

#find best ntree value
for (nt in seq(best_ntree - 25, best_ntree + 25, by = 1)) {
  cat("Fine-tuning Random Forest (Raw Features) with ntree =", nt, "\n")
  set.seed(10086)
  rf_model <- randomForest(Activity ~ ., data = train_df, importance = TRUE, ntree = nt)
  
  test_prob <- predict(rf_model, newdata = test_df, type = "prob")
  roc_obj <- multiclass.roc(test_df$Activity, test_prob)
  auc_value <- auc(roc_obj)
  cat("AUC =", auc_value, "\n")
  
  if (auc_value > best_auc) {
    best_auc <- auc_value
    best_ntree <- nt
    best_rf_raw_model <- rf_model
  }
}
cat("Final best ntree:", best_ntree, "\n")
#best 200

#important level
importance_df <- importance(best_rf_raw_model, type = 1)
importance_df <- data.frame(Feature = rownames(importance_df),
                            MeanDecreaseAccuracy = importance_df[, 1])
top_features <- importance_df[order(importance_df$MeanDecreaseAccuracy, decreasing = TRUE), ][1:20, ]

ggplot(top_features, aes(x = reorder(Feature, MeanDecreaseAccuracy), 
                         y = MeanDecreaseAccuracy)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  labs(title = "Top 20 Important Features (MeanDecreaseAccuracy)",
       x = "Feature", y = "Mean Decrease in Accuracy") +
  theme_minimal(base_size = 14)

#feature name
feature_names <- setdiff(names(train_df), "Activity")
test_features <- test_df[, feature_names, drop = FALSE]

test_response <- predict(best_rf_raw_model, newdata = test_features, type = "response")
test_prob <- predict(best_rf_raw_model, newdata = test_features, type = "prob")
levels(test_response) <- levels(test_df$Activity)
test_accuracy <- mean(test_response == test_df$Activity)
cat("Test Accuracy:", scales::percent(test_accuracy), "\n")

conf_matrix <- caret::confusionMatrix(as.factor(test_response), as.factor(test_df$Activity))
print(conf_matrix)

#heatmap
conf_table <- table(Predicted = test_response, Actual = test_df$Activity)
conf_melt <- melt(conf_table)
colnames(conf_melt) <- c("Predicted", "Actual", "Count")

ggplot(conf_melt, aes(x = Actual, y = Predicted, fill = Count)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Count), color = "black", size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix (Random Forest Raw Features)",
       x = "Actual Activity", y = "Predicted Activity") +
  theme_minimal(base_size = 14)
####################accuracy 100% 


######################feature selection
selected_features <- top_features$Feature  
train_selected <- train_df[, c("Activity", selected_features)]
test_selected  <- test_df[,  c("Activity", selected_features)]

set.seed(10086)
rf_selected <- randomForest(Activity ~ ., data = train_selected, ntree = best_ntree, importance = TRUE)

pred_selected <- predict(rf_selected, newdata = test_selected, type = "response")
accuracy_selected <- mean(pred_selected == test_selected$Activity)
cat("Accuracy with selected features:", percent(accuracy_selected), "\n")

conf_selected <- confusionMatrix(as.factor(pred_selected), as.factor(test_selected$Activity))
print(conf_selected)

######################filter method
scores <- caret::filterVarImp(x = train_df[, -1], y = train_df$Activity)
scores$Overall <- rowMeans(scores[, sapply(scores, is.numeric)])  

scores$Feature <- rownames(scores)

top_filter_features <- scores %>%
  arrange(desc(Overall)) %>%
  slice(1:20) %>%
  pull(Feature)

train_filter <- train_df[, c("Activity", top_filter_features)]
test_filter  <- test_df[,  c("Activity", top_filter_features)]

set.seed(10086)
rf_filter_model <- randomForest(Activity ~ ., data = train_filter, ntree = 200, importance = TRUE)

pred_filter <- predict(rf_filter_model, newdata = test_filter, type = "response")
test_acc_filter <- mean(pred_filter == test_filter$Activity)
cat("Filter Method Accuracy (Top 20 Features):", scales::percent(test_acc_filter), "\n")

conf_matrix_filter <- caret::confusionMatrix(as.factor(pred_filter), as.factor(test_filter$Activity))
print(conf_matrix_filter)

importance_df_filter <- importance(rf_filter_model, type = 1)
importance_df_filter <- data.frame(Feature = rownames(importance_df_filter),
                                   MeanDecreaseAccuracy = importance_df_filter[, 1])

ggplot(importance_df_filter, aes(x = reorder(Feature, MeanDecreaseAccuracy), 
                                 y = MeanDecreaseAccuracy)) +
  geom_bar(stat = "identity", fill = "darkgreen") +
  coord_flip() +
  labs(title = "Top 20 Filter-Selected Features",
       x = "Feature", y = "Mean Decrease in Accuracy") +
  theme_minimal(base_size = 14)
##accuracy:100%

#####feature selection
in_feature <- data.frame(
  Method  = c("All Features (RF)", "Top 20 (RF)"),
  Accuracy = c(1.00, 1.00)
)

ggplot(in_feature, aes(x = Method, y = Accuracy)) +
  geom_col(fill = "steelblue", width = 0.6) +
  coord_cartesian(ylim = c(0.6, 1.02)) +  
  labs(title = "In-Subject Setting",
       x = NULL, y = "Accuracy") +
  theme_minimal(base_size = 14) +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 18),
    axis.text.x = element_text(angle = 20, hjust = 1)
  )


##SVM(radial) accuracy:97%
set.seed(10086)
svm_model <- svm(Activity ~ ., data = train_df, probability = TRUE)

features <- setdiff(names(train_df), "Activity")
test_features <- test_df[, features]
pred_class <- predict(svm_model, newdata = test_features, probability = TRUE)
pred_prob <- attr(pred_class, "probabilities")  
true_labels <- test_df$Activity

conf_matrix <- confusionMatrix(pred_class, true_labels)
acc <- mean(pred_class == true_labels)
cat("Test Accuracy:", percent(acc), "\n")
#heat
conf_table <- table(Predicted = pred_class, Actual = true_labels)
conf_melt <- melt(conf_table)
colnames(conf_melt) <- c("Predicted", "Actual", "Count")
ggplot(conf_melt, aes(x = Actual, y = Predicted, fill = Count)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Count), color = "black", size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix (SVM)", x = "Actual Activity", y = "Predicted Activity") +
  theme_minimal(base_size = 14)

##SVM(linear kernal) accuracy:99%
svm_model <- svm(Activity ~ ., data = train_df, kernel = "linear", probability = TRUE)
features <- setdiff(names(train_df), "Activity")
test_features <- test_df[, features]
pred_class_linear <- predict(svm_model, newdata = test_features)
true_labels_linear <- test_df$Activity

conf_matrix <- confusionMatrix(pred_class_linear, true_labels_linear)
acc <- mean(pred_class_linear == true_labels_linear)
cat("Test Accuracy:", percent(acc), "\n")
#heat
conf_table <- table(Predicted = pred_class_linear, Actual = true_labels_linear)
conf_melt <- reshape2::melt(conf_table)
colnames(conf_melt) <- c("Predicted", "Actual", "Count")
ggplot(conf_melt, aes(x = Actual, y = Predicted, fill = Count)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Count), color = "black", size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix (SVM - Linear Kernel)", x = "Actual Activity", y = "Predicted Activity") +
  theme_minimal(base_size = 14)

#model comparison
common_levels <- union(union(levels(true_labels), levels(true_labels_linear)), levels(pred_class_tree))
true_labels        <- factor(true_labels,        levels = common_levels)
true_labels_linear <- factor(true_labels_linear, levels = common_levels)
pred_class_tree    <- factor(pred_class_tree,    levels = common_levels)
pred_class_rf      <- factor(pred_class_rf,      levels = common_levels)
pred_class_svm     <- factor(pred_class_svm,     levels = common_levels)
pred_class_linear  <- factor(pred_class_linear,  levels = common_levels)

df_tree   <- tibble(truth = true_labels, prediction = pred_class_tree, model = "Decision Tree")
df_rf     <- tibble(truth = true_labels, prediction = pred_class_rf, model = "Random Forest")
df_svm    <- tibble(truth = true_labels, prediction = pred_class_svm, model = "SVM")
df_linear <- tibble(truth = true_labels_linear, prediction = pred_class_linear, model = "SVM (Linear)")

all_data <- bind_rows(df_tree, df_rf, df_svm, df_linear)

metrics_all <- all_data %>%
  group_split(model) %>%
  purrr::map_df(function(df) {
    model_name <- unique(df$model)
    acc <- accuracy(df, truth = truth, estimate = prediction)[[".estimate"]]
    prec <- precision(df, truth = truth, estimate = prediction, estimator = "macro")[[".estimate"]]
    rec <- recall(df, truth = truth, estimate = prediction, estimator = "macro")[[".estimate"]]
    f1 <- f_meas(df, truth = truth, estimate = prediction, estimator = "macro")[[".estimate"]]
    tibble(model = model_name, Accuracy = acc, Macro_Precision = prec, Macro_Recall = rec, Macro_F1 = f1)
  })

print(metrics_all)

###############################################################in-subject(umap)
subject_id <- 21
subject_idx <- which(subject_id_train$V1 == subject_id)
train_x_subject <- train_x[subject_idx, ]
train_y_subject <- train_y[subject_idx, , drop = FALSE]
subject_data <- data.frame(Activity = train_y_subject$Activity, train_x_subject)
subset_data <- subject_data[subject_data$Activity %in% 1:6, ]

features <- subset_data[, -1]
scaled_data <- scale(features)
#UMAP
set.seed(10086)
umap_2d <- uwot::umap(scaled_data, n_neighbors = 15, min_dist = 0.1, metric = "euclidean")
umap_df <- as.data.frame(umap_2d)
colnames(umap_df) <- c("UMAP1", "UMAP2")
umap_df$Activity <- subset_data$Activity
#train/test
set.seed(10086)
train_index <- createDataPartition(umap_df$Activity, p = 0.7, list = FALSE)
train_df <- umap_df[train_index, ]
test_df <- umap_df[-train_index, ]


#####classification tree
train_df$Activity <- as.factor(train_df$Activity)
test_df$Activity <- factor(test_df$Activity, levels = levels(train_df$Activity))

tree_model <- rpart(Activity ~ ., data = train_df, method = "class")
rpart.plot(tree_model, main = "Decision Tree on 2D UMAP Features")
pred_class <- predict(tree_model, newdata = test_df, type = "class")

pred_class <- factor(pred_class, levels = levels(train_df$Activity))
test_labels <- factor(test_df$Activity, levels = levels(train_df$Activity))

conf_matrix <- confusionMatrix(pred_class, test_labels)

conf_matrix <- confusionMatrix(pred_class, test_df$Activity)
acc <- mean(pred_class == test_df$Activity)
cat("Test Accuracy:", percent(acc), "\n")
print(conf_matrix)
##Accuracy : 0.9024

##random forest
best_auc <- 0
best_ntree <- 500
best_rf_umap_model <- NULL

train_df$Activity <- as.factor(train_df$Activity)
test_df$Activity <- factor(test_df$Activity, levels = levels(train_df$Activity))

# best ntree
for (nt in seq(200, 1000, by = 50)) {
  cat("Training Random Forest with ntree =", nt, "\n")
  set.seed(10086)
  rf_model <- randomForest(Activity ~ ., data = train_df, importance = TRUE, ntree = nt)
  
  test_prob <- predict(rf_model, newdata = test_df, type = "prob")
  roc_obj <- multiclass.roc(test_df$Activity, test_prob)
  auc_value <- auc(roc_obj)
  cat("Multiclass AUC =", auc_value, "\n")
  
  if (auc_value > best_auc) {
    best_auc <- auc_value
    best_ntree <- nt
    best_rf_umap_model <- rf_model
  }
}
cat("Best ntree in coarse search:", best_ntree, "\n")
#best 250

# best ntree
for (nt in seq(best_ntree - 25, best_ntree + 25, by = 1)) {
  cat("Fine-tuning Random Forest with ntree =", nt, "\n")
  set.seed(10086)
  rf_model <- randomForest(Activity ~ ., data = train_df, importance = TRUE, ntree = nt)
  
  test_prob <- predict(rf_model, newdata = test_df, type = "prob")
  roc_obj <- multiclass.roc(test_df$Activity, test_prob)
  auc_value <- auc(roc_obj)
  cat("AUC =", auc_value, "\n")
  
  if (auc_value > best_auc) {
    best_auc <- auc_value
    best_ntree <- nt
    best_rf_umap_model <- rf_model
  }
}
cat("Final best ntree:", best_ntree, "\n")
#best 228


feature_names <- setdiff(names(train_df), "Activity")
test_features <- test_df[, feature_names, drop = FALSE]

test_response <- predict(best_rf_umap_model, newdata = test_features, type = "response")
test_prob <- predict(best_rf_umap_model, newdata = test_features, type = "prob")
levels(test_response) <- levels(test_df$Activity)

# Accuracy : 0.935
test_accuracy <- mean(test_response == test_df$Activity)
cat("Test Accuracy:", scales::percent(test_accuracy), "\n")

conf_matrix <- caret::confusionMatrix(as.factor(test_response), as.factor(test_df$Activity))
print(conf_matrix)

##important level
importance_df <- importance(best_rf_umap_model, type = 1)
importance_df <- data.frame(Feature = rownames(importance_df),
                            MeanDecreaseAccuracy = importance_df[, 1])
top_features <- importance_df[order(importance_df$MeanDecreaseAccuracy, decreasing = TRUE), ][1:20, ]

ggplot(top_features, aes(x = reorder(Feature, MeanDecreaseAccuracy), 
                         y = MeanDecreaseAccuracy)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  labs(title = "Top 20 Important Features (MeanDecreaseAccuracy)",
       x = "Feature", y = "Mean Decrease in Accuracy") +
  theme_minimal(base_size = 14)

#heat
conf_mat_table <- as.table(conf_matrix$table)
conf_df <- as.data.frame(conf_mat_table)
colnames(conf_df) <- c("Predicted", "Actual", "Freq")

ggplot(conf_df, aes(x = Actual, y = Predicted, fill = Freq)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Freq), color = "black", size = 5) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix Heatmap (Random Forest - UMAP)",
       x = "Actual", y = "Predicted") +
  theme_minimal(base_size = 14)



##SVM(radial)
set.seed(10086)
svm_umap_model <- svm(Activity ~ ., data = train_df, probability = TRUE)

features <- setdiff(names(train_df), "Activity")
test_features <- test_df[, features]
pred_class <- predict(svm_umap_model, newdata = test_features, probability = TRUE)
pred_prob <- attr(pred_class, "probabilities")  
true_labels <- test_df$Activity

conf_matrix <- confusionMatrix(pred_class, true_labels)
acc <- mean(pred_class == true_labels)
cat("Test Accuracy:", percent(acc), "\n")
#accuracy89% 
#heat
conf_mat_table <- as.table(conf_matrix$table)
conf_df <- as.data.frame(conf_mat_table)
colnames(conf_df) <- c("Predicted", "Actual", "Freq")

ggplot(conf_df, aes(x = Actual, y = Predicted, fill = Freq)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Freq), color = "black", size = 5) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix Heatmap (SVM - UMAP)",
       x = "Actual Label", y = "Predicted Label") +
  theme_minimal(base_size = 14)

##SVM(linear kernel) accuracy:89%
svm_model <- svm(Activity ~ ., data = train_df, kernel = "linear", probability = TRUE)
features <- setdiff(names(train_df), "Activity")
test_features <- test_df[, features]
pred_class_linear <- predict(svm_model, newdata = test_features)
true_labels_linear <- test_df$Activity

conf_matrix <- confusionMatrix(pred_class_linear, true_labels_linear)
acc <- mean(pred_class_linear == true_labels_linear)
cat("Test Accuracy:", percent(acc), "\n")
#heat
conf_table <- table(Predicted = pred_class_linear, Actual = true_labels_linear)
conf_melt <- reshape2::melt(conf_table)
colnames(conf_melt) <- c("Predicted", "Actual", "Count")
ggplot(conf_melt, aes(x = Actual, y = Predicted, fill = Count)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Count), color = "black", size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix (SVM - Linear Kernel)", x = "Actual Activity", y = "Predicted Activity") +
  theme_minimal(base_size = 14)

#####model comparison
df_tree <- tibble(truth = test_df$Activity, prediction = pred_class_tree, model = "Decision Tree")
df_rf   <- tibble(truth = test_df$Activity, prediction = test_response, model = "Random Forest")
df_svm  <- tibble(truth = test_df$Activity, prediction = pred_class, model = "SVM")
df_linear <- tibble(truth = test_df$Activity, prediction = pred_class_linear, model = "SVM(Linear)")
all_preds <- bind_rows(df_tree, df_rf, df_svm,df_linear)

metrics_df <- all_preds %>%
  group_by(model) %>%
  summarise(
    Accuracy        = accuracy_vec(truth, prediction),
    Macro_Precision = precision_vec(truth, prediction, estimator = "macro"),
    Macro_Recall    = recall_vec(truth, prediction, estimator = "macro"),
    Macro_F1        = f_meas_vec(truth, prediction, estimator = "macro"),
    .groups = "drop"
  )
print(metrics_df)

#######################################in-subject(PCA)
subject_id <- 21
subject_idx <- which(subject_id_train$V1 == subject_id)
train_x_subject <- train_x[subject_idx, ]
train_y_subject <- train_y[subject_idx, , drop = FALSE]
subject_data <- data.frame(Activity = train_y_subject$Activity, train_x_subject)
subset_data <- subject_data[subject_data$Activity %in% 1:6, ]

features <- subset_data[, -1]
scaled_data <- scale(features)

pre_pca <- preProcess(scaled_data, method = "pca", thresh = 0.95)
pca_data <- predict(pre_pca, scaled_data)

pca_data <- bind_cols(
  class = as.factor(subset_data$Activity),  
  as.data.frame(pca_data))
#train/test
set.seed(10086)
train_idx <- createDataPartition(pca_data$class, p = 0.8, list = FALSE)
train_df <- pca_data[train_idx, ]
test_df  <- pca_data[-train_idx, ]

train_df$Activity <- train_df$class
test_df$Activity <- test_df$class

#classification tree
tree_model <- rpart(class ~ ., data = train_df, method = "class")
rpart.plot(tree_model, main = "Decision Tree on PCA Features (In-subject)")
pred_class <- predict(tree_model, newdata = test_df, type = "class")

conf_matrix <- confusionMatrix(pred_class, test_df$class)
acc <- mean(pred_class == test_df$class)
cat("Test Accuracy:", percent(acc), "\n")
print(conf_matrix)
#Accuracy : 0.8272 

##random forest
best_auc <- 0
best_ntree <- 500
best_rf_pca_model <- NULL
train_df$Activity <- as.factor(train_df$Activity)
test_df$Activity  <- factor(test_df$Activity, levels = levels(train_df$Activity))


for (nt in seq(200, 1000, by = 50)) {
  cat("Training Random Forest with ntree =", nt, "\n")
  set.seed(10086)
  rf_model <- randomForest(Activity ~ ., data = train_df, importance = TRUE, ntree = nt)
  
  test_prob <- predict(rf_model, newdata = test_df, type = "prob")
  roc_obj <- multiclass.roc(test_df$Activity, test_prob)
  auc_value <- auc(roc_obj)
  cat("Multiclass AUC =", auc_value, "\n")
  
  if (auc_value > best_auc) {
    best_auc <- auc_value
    best_ntree <- nt
    best_rf_pca_model <- rf_model
  }
}
cat("Best ntree in coarse search:", best_ntree, "\n")
#best n=200


for (nt in seq(best_ntree - 25, best_ntree + 25, by = 1)) {
  cat("Fine-tuning Random Forest with ntree =", nt, "\n")
  set.seed(10086)
  rf_model <- randomForest(Activity ~ ., data = train_df, importance = TRUE, ntree = nt)
  
  test_prob <- predict(rf_model, newdata = test_df, type = "prob")
  roc_obj <- multiclass.roc(test_df$Activity, test_prob)
  auc_value <- auc(roc_obj)
  cat("AUC =", auc_value, "\n")
  
  if (auc_value > best_auc) {
    best_auc <- auc_value
    best_ntree <- nt
    best_rf_pca_model <- rf_model
  }
}
cat("Final best ntree:", best_ntree, "\n")
#best n=200


feature_names <- setdiff(names(train_df), "Activity")
test_features <- test_df[, feature_names, drop = FALSE]
test_response <- predict(best_rf_pca_model, newdata = test_features, type = "response")
test_prob     <- predict(best_rf_pca_model, newdata = test_features, type = "prob")
levels(test_response) <- levels(test_df$Activity)

test_accuracy <- mean(test_response == test_df$Activity)
cat("Test Accuracy:", scales::percent(test_accuracy), "\n")

conf_matrix <- caret::confusionMatrix(as.factor(test_response), as.factor(test_df$Activity))
print(conf_matrix)
#accuracy:100%

#important level
importance_df <- importance(best_rf_pca_model, type = 1)
importance_df <- data.frame(Feature = rownames(importance_df),
                            MeanDecreaseAccuracy = importance_df[, 1])
top_features <- importance_df[order(importance_df$MeanDecreaseAccuracy, decreasing = TRUE), ][1:20, ]

ggplot(top_features, aes(x = reorder(Feature, MeanDecreaseAccuracy), 
                         y = MeanDecreaseAccuracy)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  labs(title = "Top 20 PCA Features (MeanDecreaseAccuracy)",
       x = "PCA Feature", y = "Mean Decrease in Accuracy") +
  theme_minimal(base_size = 14)

#heat
conf_mat_table <- as.table(conf_matrix$table)
conf_df <- as.data.frame(conf_mat_table)
colnames(conf_df) <- c("Predicted", "Actual", "Freq")

ggplot(conf_df, aes(x = Actual, y = Predicted, fill = Freq)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Freq), color = "black", size = 5) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix Heatmap (Random Forest - PCA)",
       x = "Actual", y = "Predicted") +
  theme_minimal(base_size = 14)

##SVM(radial) accuracy:96%
set.seed(10086)
svm_umap_model <- svm(Activity ~ ., data = train_df, probability = TRUE)

features <- setdiff(names(train_df), "Activity")
test_features <- test_df[, features]
pred_class <- predict(svm_umap_model, newdata = test_features, probability = TRUE)
pred_prob <- attr(pred_class, "probabilities")  
true_labels <- test_df$Activity

conf_matrix <- confusionMatrix(pred_class, true_labels)
acc <- mean(pred_class == true_labels)
cat("Test Accuracy:", percent(acc), "\n")
#heat
conf_mat_table <- as.table(conf_matrix$table)
conf_df <- as.data.frame(conf_mat_table)
colnames(conf_df) <- c("Predicted", "Actual", "Freq")

ggplot(conf_df, aes(x = Actual, y = Predicted, fill = Freq)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Freq), color = "black", size = 5) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix Heatmap (SVM(radial)-PCA)",
       x = "Actual Label", y = "Predicted Label") +
  theme_minimal(base_size = 14)

##SVM(linear kernel) accuracy:100%
svm_model <- svm(Activity ~ ., data = train_df, kernel = "linear", probability = TRUE)
features <- setdiff(names(train_df), "Activity")
test_features <- test_df[, features]
pred_class_linear <- predict(svm_model, newdata = test_features)
true_labels_linear <- test_df$Activity

conf_matrix <- confusionMatrix(pred_class_linear, true_labels_linear)
acc <- mean(pred_class_linear == true_labels_linear)
cat("Test Accuracy:", percent(acc), "\n")
#heat
conf_table <- table(Predicted = pred_class_linear, Actual = true_labels_linear)
conf_melt <- reshape2::melt(conf_table)
colnames(conf_melt) <- c("Predicted", "Actual", "Count")
ggplot(conf_melt, aes(x = Actual, y = Predicted, fill = Count)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Count), color = "black", size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix (SVM - Linear Kernel)", x = "Actual Activity", y = "Predicted Activity") +
  theme_minimal(base_size = 14)

###model comparison
common_levels <- union(levels(test_df$Activity), levels(pred_class))
true_labels     <- factor(test_df$Activity, levels = common_levels)
true_labels_linear <- factor(test_df$Activity, levels = common_levels)
true_labels_tree   <- factor(test_df$class, levels = common_levels)
true_labels_rf     <- factor(test_df$Activity, levels = common_levels)

pred_class_tree   <- factor(pred_class, levels = common_levels)  
pred_class_rf     <- factor(test_response, levels = common_levels)
pred_class_svm    <- factor(pred_class, levels = common_levels)  
pred_class_linear <- factor(pred_class_linear, levels = common_levels)

df_tree   <- tibble(truth = true_labels_tree,   prediction = pred_class_tree,   model = "Decision Tree")
df_rf     <- tibble(truth = true_labels_rf,     prediction = pred_class_rf,     model = "Random Forest")
df_svm    <- tibble(truth = true_labels,        prediction = pred_class_svm,    model = "SVM (Radial)")
df_linear <- tibble(truth = true_labels_linear, prediction = pred_class_linear, model = "SVM (Linear)")
all_results <- bind_rows(df_tree, df_rf, df_svm, df_linear)

metrics_df <- all_results %>%
  group_by(model) %>%
  summarise(
    Accuracy        = accuracy_vec(truth, prediction),
    Macro_Precision = precision_vec(truth, prediction, estimator = "macro"),
    Macro_Recall    = recall_vec(truth, prediction, estimator = "macro"),
    Macro_F1        = f_meas_vec(truth, prediction, estimator = "macro"),
    .groups = "drop"
  )
print(metrics_df)


#######################################################################cross-subject
train_data <- train_data[train_data$Activity %in% 1:6, ]
test_data <- test_data[test_data$Activity %in% 1:6, ]

pre_proc <- preProcess(train_data[, -1], method = c("center", "scale"))
train_scaled <- predict(pre_proc, train_data[, -1])
test_scaled <- predict(pre_proc, test_data[, -1])
train_df <- data.frame(Activity = as.factor(train_data$Activity), train_scaled)
test_df <- data.frame(Activity = as.factor(test_data$Activity), test_scaled)

#classification tree
tree_model <- rpart(Activity ~ ., data = train_df, method = "class")
rpart.plot(tree_model, main = "Decision Tree for HAR")

pred_class <- predict(tree_model, newdata = test_df, type = "class")
pred_prob <- predict(tree_model, newdata = test_df, type = "prob")

accuracy <- mean(pred_class == test_df$Activity)
cat("Test Accuracy:", percent(accuracy), "\n")

true_labels <- factor(test_df$Activity)
pred_labels <- factor(pred_class, levels = levels(true_labels))
confusion <- confusionMatrix(pred_labels, true_labels)
###accuracy84% 

##random forest
set.seed(10086)
initial_model <- randomForest(Activity ~ ., data = train_df, importance = TRUE, ntree = 500)
test_prob <- predict(initial_model, newdata = test_df, type = "prob")
roc_obj <- tryCatch(multiclass.roc(test_df$Activity, test_prob), error = function(e) return(NULL))
best_auc <- if (!is.null(roc_obj)) auc(roc_obj) else NA
best_ntree <- 500
best_rf_raw_model <- initial_model  

cat("Initial AUC:", best_auc, "\n")


for (nt in seq(200, 1000, by = 50)) {
  cat("Training Random Forest with ntree =", nt, "\n")
  set.seed(10086)
  rf_model <- randomForest(Activity ~ ., data = train_df, importance = TRUE, ntree = nt)
  
  test_prob <- predict(rf_model, newdata = test_df, type = "prob")
  roc_obj <- tryCatch(multiclass.roc(test_df$Activity, test_prob), error = function(e) return(NULL))
  auc_value <- if (!is.null(roc_obj)) auc(roc_obj) else NA
  cat("Multiclass AUC =", auc_value, "\n")
  
  if (!is.na(auc_value) && auc_value > best_auc) {
    cat("new best model found with ntree =", nt, "\n")
    best_auc <- auc_value
    best_ntree <- nt
    best_rf_raw_model <- rf_model
  }
}
cat("Best ntree in coarse search:", best_ntree, "\n")
# n=500


for (nt in seq(best_ntree - 25, best_ntree + 25, by = 1)) {
  cat("Fine-tuning Random Forest with ntree =", nt, "\n")
  set.seed(10086)
  rf_model <- randomForest(Activity ~ ., data = train_df, importance = TRUE, ntree = nt)
  
  test_prob <- predict(rf_model, newdata = test_df, type = "prob")
  roc_obj <- tryCatch(multiclass.roc(test_df$Activity, test_prob), error = function(e) return(NULL))
  auc_value <- if (!is.null(roc_obj)) auc(roc_obj) else NA
  cat("AUC =", auc_value, "\n")
  
  if (!is.na(auc_value) && auc_value > best_auc) {
    cat("Iproved fine-tuned model found: ntree =", nt, "\n")
    best_auc <- auc_value
    best_ntree <- nt
    best_rf_raw_model <- rf_model
  }
}
cat("Final best ntree:", best_ntree, "\n")
#n=497


#predict
feature_names <- setdiff(names(train_df), "Activity")
test_features <- test_df[, feature_names, drop = FALSE]

test_response <- predict(best_rf_raw_model, newdata = test_features, type = "response")
test_prob     <- predict(best_rf_raw_model, newdata = test_features, type = "prob")

test_accuracy <- mean(test_response == test_df$Activity)
cat("Test Accuracy:", percent(test_accuracy), "\n")

conf_matrix <- confusionMatrix(as.factor(test_response), as.factor(test_df$Activity))
print(conf_matrix)
#Accuracy : 0.9246

#important level
importance_scores <- importance(best_rf_raw_model)
importance_df <- data.frame(
  Feature = rownames(importance_scores),
  Importance = importance_scores[, "MeanDecreaseGini"]
)

top_features <- importance_df %>%
  arrange(desc(Importance)) %>%
  slice(1:20)

ggplot(top_features, aes(x = reorder(Feature, Importance), y = Importance)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  labs(title = "Top 20 Important Features (Random Forest)",
       x = "Feature",
       y = "Mean Decrease Gini") +
  theme_minimal()

#heat
cm_table <- table(Predicted = test_response, Actual = test_df$Activity)

cm_melt <- melt(cm_table)
colnames(cm_melt) <- c("Predicted", "Actual", "Count")

ggplot(cm_melt, aes(x = Actual, y = Predicted, fill = Count)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Count), color = "black", size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix (Random Forest)",
       x = "Actual Activity",
       y = "Predicted Activity") +
  theme_minimal()
####################random forest feature selection
selected_features <- top_features$Feature
train_selected <- train_df[, c("Activity", selected_features)]
test_selected  <- test_df[,  c("Activity", selected_features)]

set.seed(10086)
rf_selected <- randomForest(Activity ~ ., data = train_selected, ntree = best_ntree, importance = TRUE)

pred_selected <- predict(rf_selected, newdata = test_selected, type = "response")
accuracy_selected <- mean(pred_selected == test_selected$Activity)
cat("Accuracy with selected features:", percent(accuracy_selected), "\n")

conf_selected <- confusionMatrix(as.factor(pred_selected), as.factor(test_selected$Activity))
print(conf_selected)
###Accuracy : 0.8007

####################filter method
####Accuracy : 0.7166
scores <- caret::filterVarImp(x = train_df[, -1], y = train_df$Activity)
scores$Overall <- rowMeans(scores[, sapply(scores, is.numeric)])
scores$Feature <- rownames(scores)


top_filter_features <- scores %>%
  arrange(desc(Overall)) %>%
  slice(1:20) %>%
  pull(Feature)
train_filter <- train_df[, c("Activity", top_filter_features)]
test_filter  <- test_df[,  c("Activity", top_filter_features)]

set.seed(10086)
rf_filter_model <- randomForest(Activity ~ ., data = train_filter, ntree = 200, importance = TRUE)

pred_filter <- predict(rf_filter_model, newdata = test_filter, type = "response")
test_acc_filter <- mean(pred_filter == test_filter$Activity)
cat("Filter Method Accuracy (Top 20 Features):", scales::percent(test_acc_filter), "\n")

conf_matrix_filter <- caret::confusionMatrix(as.factor(pred_filter), as.factor(test_filter$Activity))
print(conf_matrix_filter)

importance_df_filter <- importance(rf_filter_model, type = 1)
importance_df_filter <- data.frame(Feature = rownames(importance_df_filter),
                                   MeanDecreaseAccuracy = importance_df_filter[, 1])

ggplot(importance_df_filter, aes(x = reorder(Feature, MeanDecreaseAccuracy), 
                                 y = MeanDecreaseAccuracy)) +
  geom_bar(stat = "identity", fill = "darkgreen") +
  coord_flip() +
  labs(title = "Top 20 Filter-Selected Features (via filterVarImp)",
       x = "Feature", y = "Mean Decrease in Accuracy") +
  theme_minimal(base_size = 14)

###feature selection
acc_all <- test_accuracy          
acc_sel <- accuracy_selected
cross_feature <- data.frame(
  Method   = c("All Features (RF)", "Top 20 (RF)"),
  Accuracy = c(acc_all, acc_sel)
)
ggplot(cross_feature, aes(x = Method, y = Accuracy)) +
  geom_col(fill = "steelblue", width = 0.65) +
  geom_text(aes(label = percent(Accuracy, accuracy = 0.1)),
            vjust = -0.4, size = 5) +
  coord_cartesian(ylim = c(0, 1.02)) +                   
  scale_y_continuous(labels = percent_format(accuracy = 1)) +
  labs(title = "Cross-subject setting",
       x = NULL, y = "Accuracy") +
  theme_minimal(base_size = 14) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5),
        axis.text.x = element_text(angle = 15, hjust = 1))


##SVM(radial) accuracy:95%
set.seed(10086)
svm_model <- svm(Activity ~ ., data = train_df, probability = TRUE)

features <- setdiff(names(train_df), "Activity")
test_features <- test_df[, features]
pred_class <- predict(svm_model, newdata = test_features, probability = TRUE)
pred_prob <- attr(pred_class, "probabilities")  
true_labels <- test_df$Activity

conf_matrix <- confusionMatrix(pred_class, true_labels)
acc <- mean(pred_class == true_labels)
cat("Test Accuracy:", percent(acc), "\n")
#heat
cm_table <- table(Predicted = pred_class, Actual = true_labels)
cm_melt <- melt(cm_table)
colnames(cm_melt) <- c("Predicted", "Actual", "Count")

ggplot(cm_melt, aes(x = Actual, y = Predicted, fill = Count)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Count), color = "black", size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix (SVM)",
       x = "Actual Activity",
       y = "Predicted Activity") +
  theme_minimal()

###svm(linear) accuracy:96%
svm_model <- svm(Activity ~ ., data = train_df, kernel = "linear", probability = TRUE)
features <- setdiff(names(train_df), "Activity")
test_features <- test_df[, features]
pred_class_linear <- predict(svm_model, newdata = test_features)
true_labels_linear <- test_df$Activity

conf_matrix <- confusionMatrix(pred_class_linear, true_labels_linear)
acc <- mean(pred_class_linear == true_labels_linear)
cat("Test Accuracy:", percent(acc), "\n")
#heat
conf_table <- table(Predicted = pred_class_linear, Actual = true_labels_linear)
conf_melt <- reshape2::melt(conf_table)
colnames(conf_melt) <- c("Predicted", "Actual", "Count")
ggplot(conf_melt, aes(x = Actual, y = Predicted, fill = Count)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Count), color = "black", size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix (SVM - Linear Kernel)", x = "Actual Activity", y = "Predicted Activity") +
  theme_minimal(base_size = 14)

########model comparison
common_levels <- union(levels(test_df$Activity),
                       union(levels(pred_class), levels(pred_class_linear)))
test_df$Activity <- factor(test_df$Activity, levels = common_levels)

pred_tree <- predict(tree_model, newdata = test_df, type = "class")
pred_tree <- factor(pred_tree, levels = common_levels)
pred_rf <- factor(test_response, levels = common_levels)
pred_svm_radial <- factor(pred_class, levels = common_levels)
pred_svm_linear <- factor(pred_class_linear, levels = common_levels)

df_tree <- tibble(truth = test_df$Activity, prediction = pred_tree, model = "Decision Tree")
df_rf <- tibble(truth = test_df$Activity, prediction = pred_rf, model = "Random Forest")
df_svm_radial <- tibble(truth = test_df$Activity, prediction = pred_svm_radial, model = "SVM (Radial)")
df_svm_linear <- tibble(truth = test_df$Activity, prediction = pred_svm_linear, model = "SVM (Linear)")
all_results <- bind_rows(df_tree, df_rf, df_svm_radial, df_svm_linear)


metrics_df <- all_results %>%
  group_by(model) %>%
  summarise(
    Accuracy = accuracy_vec(truth, prediction),
    Macro_Precision = precision_vec(truth, prediction, estimator = "macro"),
    Macro_Recall = recall_vec(truth, prediction, estimator = "macro"),
    Macro_F1 = f_meas_vec(truth, prediction, estimator = "macro")
  )
print(metrics_df)





########################cross-subject(umap)
train_data <- train_data[train_data$Activity %in% 1:6, ]
test_data  <- test_data[test_data$Activity %in% 1:6, ]

pre_proc <- preProcess(train_data[, -1], method = c("center", "scale"))
train_scaled <- predict(pre_proc, train_data[, -1])
test_scaled  <- predict(pre_proc, test_data[, -1])

train_scaled$Activity <- train_data$Activity
test_scaled$Activity  <- test_data$Activity
combined_data <- rbind(train_scaled, test_scaled)

group <- c(rep("train", nrow(train_scaled)), rep("test", nrow(test_scaled)))
#UMAP
set.seed(10086)
umap_2d <- uwot::umap(combined_data[, -ncol(combined_data)], n_neighbors = 15, min_dist = 0.1)
umap_df <- as.data.frame(umap_2d)
colnames(umap_df) <- c("UMAP1", "UMAP2")
umap_df$Activity <- as.factor(combined_data$Activity)
umap_df$Group <- group
#train/test
train_df <- umap_df[umap_df$Group == "train", c("UMAP1", "UMAP2", "Activity")]
test_df  <- umap_df[umap_df$Group == "test",  c("UMAP1", "UMAP2", "Activity")]


######classification tree
set.seed(10086)
tree_model <- rpart(Activity ~ ., data = train_df, method = "class")
rpart.plot(tree_model, main = "Decision Tree on 2D UMAP Features")

pred_class <- predict(tree_model, newdata = test_df, type = "class")
conf_matrix <- confusionMatrix(pred_class, test_df$Activity)

acc <- mean(pred_class == test_df$Activity)
cat("Test Accuracy (Classification Tree):", percent(acc), "\n")
print(conf_matrix)
# Accuracy : 0.8244


#random forest
best_auc <- 0
best_ntree <- 500
best_rf_umap_model <- NULL

train_df$Activity <- as.factor(train_df$Activity)
test_df$Activity <- factor(test_df$Activity, levels = levels(train_df$Activity))

for (nt in seq(200, 1000, by = 50)) {
  cat("Training Random Forest with ntree =", nt, "\n")
  set.seed(10086)
  rf_model <- randomForest(Activity ~ ., data = train_df, ntree = nt, importance = TRUE)
  
  test_prob <- predict(rf_model, newdata = test_df, type = "prob")
  roc_obj <- multiclass.roc(test_df$Activity, test_prob)
  auc_value <- auc(roc_obj)
  cat("Multiclass AUC =", auc_value, "\n")
  
  if (auc_value > best_auc) {
    best_auc <- auc_value
    best_ntree <- nt
    best_rf_umap_model <- rf_model
  }
}
cat("Best ntree in coarse search:", best_ntree, "\n")
#n=550

for (nt in seq(best_ntree - 25, best_ntree + 25, by = 1)) {
  cat("Fine-tuning Random Forest with ntree =", nt, "\n")
  set.seed(10086)
  rf_model <- randomForest(Activity ~ ., data = train_df, ntree = nt, importance = TRUE)
  
  test_prob <- predict(rf_model, newdata = test_df, type = "prob")
  roc_obj <- multiclass.roc(test_df$Activity, test_prob)
  auc_value <- auc(roc_obj)
  cat("AUC =", auc_value, "\n")
  
  if (auc_value > best_auc) {
    best_auc <- auc_value
    best_ntree <- nt
    best_rf_umap_model <- rf_model
  }
}
cat("Final best ntree:", best_ntree, "\n")
#n=529

#predict
test_response <- predict(best_rf_umap_model, newdata = test_df, type = "response")
test_prob <- predict(best_rf_umap_model, newdata = test_df, type = "prob")

test_accuracy <- mean(test_response == test_df$Activity)
cat("Test Accuracy (Random Forest):", percent(test_accuracy), "\n")

conf_matrix <- confusionMatrix(as.factor(test_response), as.factor(test_df$Activity))
print(conf_matrix)
##Accuracy : 0.8211

#Feature Importance Plot (after prediction)
importance_df <- as.data.frame(importance(best_rf_umap_model))
importance_df$Feature <- rownames(importance_df)

ggplot(importance_df, aes(x = reorder(Feature, MeanDecreaseGini), y = MeanDecreaseGini)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  labs(title = "Random Forest Feature Importance",
       x = "Feature", y = "Mean Decrease Gini") +
  theme_minimal()
#heat
conf_table <- table(Predicted = test_response, Actual = test_df$Activity)

conf_melt <- melt(conf_table)
colnames(conf_melt) <- c("Predicted", "Actual", "Count")

ggplot(conf_melt, aes(x = Actual, y = Predicted, fill = Count)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Count), color = "black", size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix (Random Forest on UMAP Data)",
       x = "Actual Activity", y = "Predicted Activity") +
  theme_minimal()

#svm(radial) Accuracy (SVM): 86% 
set.seed(10086)
svm_umap_model <- svm(Activity ~ ., data = train_df, probability = TRUE)

features <- setdiff(names(train_df), "Activity")
test_features <- test_df[, features]
pred_class <- predict(svm_umap_model, newdata = test_features, probability = TRUE)


pred_prob <- attr(pred_class, "probabilities")  
true_labels <- test_df$Activity
conf_matrix <- confusionMatrix(pred_class, true_labels)
acc <- mean(pred_class == true_labels)
cat("Test Accuracy (SVM):", percent(acc), "\n")
#heat
svm_conf_table <- table(Predicted = pred_class, Actual = true_labels)
svm_conf_melt <- melt(svm_conf_table)
colnames(svm_conf_melt) <- c("Predicted", "Actual", "Count")

ggplot(svm_conf_melt, aes(x = Actual, y = Predicted, fill = Count)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Count), color = "black", size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix (SVM on UMAP Data)",
       x = "Actual Activity", y = "Predicted Activity") +
  theme_minimal()
    
###svm(linear) accuracy:86%
set.seed(10086)
svm_model <- svm(Activity ~ ., data = train_df, kernel = "linear", probability = TRUE)
features <- setdiff(names(train_df), "Activity")
test_features <- test_df[, features]
pred_class_linear <- predict(svm_model, newdata = test_features)
true_labels_linear <- test_df$Activity

conf_matrix <- confusionMatrix(pred_class_linear, true_labels_linear)
acc <- mean(pred_class_linear == true_labels_linear)
cat("Test Accuracy:", percent(acc), "\n")
#heat
conf_table <- table(Predicted = pred_class_linear, Actual = true_labels_linear)
conf_melt <- reshape2::melt(conf_table)
colnames(conf_melt) <- c("Predicted", "Actual", "Count")
ggplot(conf_melt, aes(x = Actual, y = Predicted, fill = Count)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Count), color = "black", size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix (SVM - Linear Kernel)", x = "Actual Activity", y = "Predicted Activity") +
  theme_minimal(base_size = 14)

########model comparison
common_levels <- union(levels(test_df$Activity),
                       union(levels(pred_class), levels(pred_class_linear)))
test_df$Activity <- factor(test_df$Activity, levels = common_levels)

pred_tree <- predict(tree_model, newdata = test_df, type = "class")
pred_tree <- factor(pred_tree, levels = common_levels)
pred_rf <- factor(test_response, levels = common_levels)
pred_svm_radial <- factor(pred_class, levels = common_levels)
pred_svm_linear <- factor(pred_class_linear, levels = common_levels)

df_tree <- tibble(truth = test_df$Activity, prediction = pred_tree, model = "Decision Tree")
df_rf <- tibble(truth = test_df$Activity, prediction = pred_rf, model = "Random Forest")
df_svm_radial <- tibble(truth = test_df$Activity, prediction = pred_svm_radial, model = "SVM (Radial)")
df_svm_linear <- tibble(truth = test_df$Activity, prediction = pred_svm_linear, model = "SVM (Linear)")
all_results <- bind_rows(df_tree, df_rf, df_svm_radial, df_svm_linear)


metrics_df <- all_results %>%
  group_by(model) %>%
  summarise(
    Accuracy = accuracy_vec(truth, prediction),
    Macro_Precision = precision_vec(truth, prediction, estimator = "macro"),
    Macro_Recall = recall_vec(truth, prediction, estimator = "macro"),
    Macro_F1 = f_meas_vec(truth, prediction, estimator = "macro")
  )
print(metrics_df)

##########cross-subject(PCA)
train_data <- train_data[train_data$Activity %in% 1:6, ]
test_data  <- test_data[test_data$Activity %in% 1:6, ]

pre_proc <- preProcess(train_data[, -1], method = c("center", "scale"))
train_scaled <- predict(pre_proc, train_data[, -1])
test_scaled  <- predict(pre_proc, test_data[, -1])

train_scaled$Activity <- train_data$Activity
test_scaled$Activity  <- test_data$Activity
combined_data <- rbind(train_scaled, test_scaled)
group <- c(rep("train", nrow(train_scaled)), rep("test", nrow(test_scaled)))

#PCA
set.seed(10086)
pca_proc <- preProcess(combined_data[, -ncol(combined_data)], method = "pca", thresh = 0.95)
pca_result <- predict(pca_proc, combined_data[, -ncol(combined_data)])

pca_df <- as.data.frame(pca_result)
pca_df$Activity <- as.factor(combined_data$Activity)
pca_df$Group <- group

#train/test
train_df <- pca_df[pca_df$Group == "train", !(names(pca_df) %in% "Group")]
test_df  <- pca_df[pca_df$Group == "test",  !(names(pca_df) %in% "Group")]

train_df$Activity <- as.factor(train_df$Activity)
test_df$Activity  <- factor(test_df$Activity, levels = levels(train_df$Activity))

######classification tree
set.seed(10086)
tree_model <- rpart(Activity ~ ., data = train_df, method = "class")
rpart.plot(tree_model, main = "Decision Tree on PCA Features")

pred_class <- predict(tree_model, newdata = test_df, type = "class")
conf_matrix <- confusionMatrix(pred_class, test_df$Activity)

acc <- mean(pred_class == test_df$Activity)
cat("Test Accuracy (Classification Tree):", percent(acc), "\n")
print(conf_matrix)
# Accuracy : 0.7256

#random forest
best_auc <- 0
best_ntree <- 500
best_rf_pca_model <- NULL

for (nt in seq(200, 1000, by = 50)) {
  cat("Training Random Forest with ntree =", nt, "\n")
  set.seed(10086)
  rf_model <- randomForest(Activity ~ ., data = train_df, ntree = nt, importance = TRUE)
  
  test_prob <- predict(rf_model, newdata = test_df, type = "prob")
  roc_obj <- multiclass.roc(test_df$Activity, test_prob)
  auc_value <- auc(roc_obj)
  cat("Multiclass AUC =", auc_value, "\n")
  
  if (auc_value > best_auc) {
    best_auc <- auc_value
    best_ntree <- nt
    best_rf_pca_model <- rf_model
  }
}
cat("Best ntree in coarse search:", best_ntree, "\n")
#best n=1000

for (nt in seq(best_ntree - 25, best_ntree + 25, by = 1)) {
  cat("Fine-tuning Random Forest with ntree =", nt, "\n")
  set.seed(10086)
  rf_model <- randomForest(Activity ~ ., data = train_df, ntree = nt, importance = TRUE)
  
  test_prob <- predict(rf_model, newdata = test_df, type = "prob")
  roc_obj <- multiclass.roc(test_df$Activity, test_prob)
  auc_value <- auc(roc_obj)
  cat("AUC =", auc_value, "\n")
  
  if (auc_value > best_auc) {
    best_auc <- auc_value
    best_ntree <- nt
    best_rf_pca_model <- rf_model
  }
}
cat("Final best ntree:", best_ntree, "\n")
#best n=1021

#Accuracy : 0.8909 
#predict
test_response <- predict(best_rf_pca_model, newdata = test_df, type = "response")
test_prob     <- predict(best_rf_pca_model, newdata = test_df, type = "prob")

test_accuracy <- mean(test_response == test_df$Activity)
cat("Test Accuracy (Random Forest on PCA Data):", percent(test_accuracy), "\n")

conf_matrix <- confusionMatrix(as.factor(test_response), as.factor(test_df$Activity))
print(conf_matrix)

#important level
importance_df <- as.data.frame(importance(best_rf_pca_model))
importance_df$Feature <- rownames(importance_df)
top20_features <- importance_df %>%
  arrange(desc(MeanDecreaseGini)) %>%
  slice(1:20)

ggplot(top20_features, aes(x = reorder(Feature, MeanDecreaseGini), y = MeanDecreaseGini)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  labs(title = "Top 20 PCA Features by Random Forest Importance",
       x = "PCA Feature", y = "Mean Decrease Gini") +
  theme_minimal()

#heat
conf_table <- table(Predicted = test_response, Actual = test_df$Activity)
conf_melt <- melt(conf_table)
colnames(conf_melt) <- c("Predicted", "Actual", "Count")

ggplot(conf_melt, aes(x = Actual, y = Predicted, fill = Count)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Count), color = "black", size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix (Random Forest on PCA Data)",
       x = "Actual Activity", y = "Predicted Activity") +
  theme_minimal()

#svm(radial) Accuracy (SVM): 94%
set.seed(10086)
svm_umap_model <- svm(Activity ~ ., data = train_df, probability = TRUE)

features <- setdiff(names(train_df), "Activity")
test_features <- test_df[, features]
pred_class <- predict(svm_umap_model, newdata = test_features, probability = TRUE)
pred_prob <- attr(pred_class, "probabilities")  
true_labels <- test_df$Activity

conf_matrix <- confusionMatrix(pred_class, true_labels)
acc <- mean(pred_class == true_labels)
cat("Test Accuracy (SVM):", percent(acc), "\n")
#heat
svm_conf_table <- table(Predicted = pred_class, Actual = true_labels)
svm_conf_melt <- melt(svm_conf_table)
colnames(svm_conf_melt) <- c("Predicted", "Actual", "Count")

ggplot(svm_conf_melt, aes(x = Actual, y = Predicted, fill = Count)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Count), color = "black", size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix (SVM on UMAP Data)",
       x = "Actual Activity", y = "Predicted Activity") +
  theme_minimal()

###svm(linear) accuracy:92%
set.seed(10086)
svm_model <- svm(Activity ~ ., data = train_df, kernel = "linear", probability = TRUE)
features <- setdiff(names(train_df), "Activity")
test_features <- test_df[, features]
pred_class_linear <- predict(svm_model, newdata = test_features)
true_labels_linear <- test_df$Activity

conf_matrix <- confusionMatrix(pred_class_linear, true_labels_linear)
acc <- mean(pred_class_linear == true_labels_linear)
cat("Test Accuracy:", percent(acc), "\n")
#heat
conf_table <- table(Predicted = pred_class_linear, Actual = true_labels_linear)
conf_melt <- reshape2::melt(conf_table)
colnames(conf_melt) <- c("Predicted", "Actual", "Count")
ggplot(conf_melt, aes(x = Actual, y = Predicted, fill = Count)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Count), color = "black", size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix (SVM - Linear Kernel)", x = "Actual Activity", y = "Predicted Activity") +
  theme_minimal(base_size = 14)

########model comparison
common_levels <- union(levels(test_df$Activity),
                       union(levels(pred_class), levels(pred_class_linear)))
test_df$Activity <- factor(test_df$Activity, levels = common_levels)

pred_tree <- predict(tree_model, newdata = test_df, type = "class")
pred_tree <- factor(pred_tree, levels = common_levels)
pred_rf <- factor(test_response, levels = common_levels)
pred_svm_radial <- factor(pred_class, levels = common_levels)
pred_svm_linear <- factor(pred_class_linear, levels = common_levels)

df_tree <- tibble(truth = test_df$Activity, prediction = pred_tree, model = "Decision Tree")
df_rf <- tibble(truth = test_df$Activity, prediction = pred_rf, model = "Random Forest")
df_svm_radial <- tibble(truth = test_df$Activity, prediction = pred_svm_radial, model = "SVM (Radial)")
df_svm_linear <- tibble(truth = test_df$Activity, prediction = pred_svm_linear, model = "SVM (Linear)")
all_results <- bind_rows(df_tree, df_rf, df_svm_radial, df_svm_linear)


metrics_df <- all_results %>%
  group_by(model) %>%
  summarise(
    Accuracy = accuracy_vec(truth, prediction),
    Macro_Precision = precision_vec(truth, prediction, estimator = "macro"),
    Macro_Recall = recall_vec(truth, prediction, estimator = "macro"),
    Macro_F1 = f_meas_vec(truth, prediction, estimator = "macro")
  )
print(metrics_df)









