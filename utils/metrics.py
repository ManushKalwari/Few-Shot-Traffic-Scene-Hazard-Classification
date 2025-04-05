import numpy as np
from sklearn.metrics import balanced_accuracy_score
import torch


def compute_balanced_accuracy(preds, labels):
    """
    Compute the mean balanced accuracy over all classes.
        1) Iterate over each class present and compute the balanced accuracy over all samples using balanced_accuracy_score(...)
        2) Compute the mean score over all classes
    s
    When using balanced_accuracy_score(), keep adjusted=False
        
    args:
        preds: Numpy array of shape (num_samples, num_classes) with predictions.
        labels: Numpy array of shape (num_samples, num_classes) with labels.
    returns:
        mean_balanced_accuracy: A single average balanced accuracy score computed over all classes
        accuracies: A list of balanced accuracy for each class
    """
    
    accuracies = []
    
    #####################################################################################
    # --------------------------- YOUR IMPLEMENTATION HERE ---------------------------- #
    #####################################################################################

    num_classes = labels.shape[1]
    
    # Iterate over each class
    for class_idx in range(num_classes):
        # Get predictions and true labels for the current class
        class_preds = preds[:, class_idx]
        class_labels = labels[:, class_idx]
        
        # Compute balanced accuracy for this class
        class_accuracy = balanced_accuracy_score(class_labels, class_preds, adjusted=False)
        accuracies.append(class_accuracy)
    
    # Compute mean balanced accuracy across all classes
    mean_balanced_accuracy = np.mean(accuracies)

    #####################################################################################
    # --------------------------- END YOUR IMPLEMENTATION ----------------------------- #
    #####################################################################################
    

    
    return mean_balanced_accuracy, accuracies

