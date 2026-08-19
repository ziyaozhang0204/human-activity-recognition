# Human Activity Recognition
## Project Background
Human Activity Recognition(HAR) aims to identify human activities from sensor measurements collected by wearable or mobile devices. In this project, 
smartphone-based accelerometer and gyroscope data are used to distinguish six common daily activities, including walking, walking upstairs, walking 
downstairs, sitting, standing, and laying.

A key challenge in HAR is that sensor patterns can very substantially across individuals, even when they perform the same activity. This makes cross-subject
generalisation more difficult than classification within the same subject. The project therefore investigates both in-subject and cross-subject settings, with
particular attention on how dimensionality reduction and different classification methods affect predictive performance.

## Data description
- Source: UCI Human Activity Recognition Dataset
- Subjects: 30 participants aged between 19-48, each waring a smartphone at the waist while performing different daily activities.
- Activities: this project focuses on six main activity classes: walking, walking upstairs, walking downstairs, sitting, standing, laying 

## EDA
- Activity Distribution: the six main activities were selected for modelling.
- Signal Patterns: raw accelerometer and gyroscope signals showed clear differences between static and dynamic activities
- Cross-Subject Variability: noticeable differences were observed across participants performing the same activity.
- Feature Correlation: Strong correlations among sensor features motivated the use of dimensionality reduction.

## Model Construction and Selection
- Models: Classification Tree, Random Forest, SVM
- Dimensionality Reduction: PCA, UMAP, Bayesian GP-LVM
- Performance: Random Forest performs best in the in-subject setting, while Linear SVM achieved the strongest performance in the cross-subject setting.

## Conclusion
- in-subject: RF achieved the best performance
- cross-subject: Linear SVM showed the strongest generalisation
  
