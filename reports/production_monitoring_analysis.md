### Production Model Monitoring and Performance Degradation

After deployment, the model would be monitored continuously to identify data drift, prediction drift and model performance degradation.

**Data drift** would be monitored by comparing incoming feature distributions with the training data. For example, changes in the distribution of playback platforms, playback start reasons or shuffle behaviour could indicate that user behaviour or the data collection process has changed. Unknown input categories and missing values would also be monitored.

**Prediction drift** would be monitored by tracking the proportion of listening events classified as skipped, together with the distribution of predicted probabilities. Unexpected changes could indicate changes in user behaviour or the model's input data.

**Model performance** would be evaluated using actual playback outcomes collected after each prediction. These outcomes would be associated with their corresponding prediction records. Performance metrics, including ROC-AUC, average precision, precision, recall and F1-score, would be calculated over rolling evaluation windows and compared with the original test results.

Since actual skip outcomes become available only after playback ends, performance monitoring would involve delayed ground-truth labels. Prediction logs would therefore store the input features, prediction, probability, timestamp and model version until the actual outcome becomes available.

If significant performance degradation is detected, the issue would be investigated and the model retrained using newer labelled data. The replacement model would undergo validation against a chronological holdout dataset before deployment. The previous model would be retained to allow rollback if the new model performs poorly.

This monitoring approach would help maintain prediction reliability as listening behaviour and incoming data change over time.
