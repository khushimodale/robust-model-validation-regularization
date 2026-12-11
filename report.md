Robust Model Validation Suite with Regularization Experiments

1. Introduction

This project explores neural network validation and regularization techniques to reduce overfitting and improve model generalization.

2. Dataset

The Breast Cancer Wisconsin dataset from Scikit-learn was used.

* Dataset contains 30 numerical features.
* Target: Benign or Malignant classification.
* Data was divided into training, validation, and testing sets.
* StandardScaler was used for feature scaling.

3. Models Implemented

Baseline Neural Network

A neural network with two hidden layers using ReLU activation and a sigmoid output layer.

Dropout Regularization

Dropout layers with a rate of 0.3 were added to reduce overfitting.

L2 Regularization

L2 weight regularization with a coefficient of 0.001 was applied to the hidden layers.

4. Training

All models were trained using:

* Optimizer: Adam
* Loss: Binary Crossentropy
* Epochs: 50
* Batch Size: 32

5. Evaluation

All three models were evaluated on the same unseen test dataset using test loss and accuracy.

6. Visualizations

The project generates:

* Baseline and Dropout learning curves.
* L2 regularization learning curve.
* Test accuracy comparison graph.

7. Conclusion

The experiments demonstrate how dropout and L2 regularization can influence neural network generalization. The learning curves and test results help identify the model that performs best on unseen data.

The best-performing model should be selected based on validation and test performance rather than training accuracy alone.