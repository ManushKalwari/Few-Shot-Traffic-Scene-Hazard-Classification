import numpy as np
from sklearn.metrics import balanced_accuracy_score



def compute_balanced_accuracy(preds, labels):
    """
    Compute the mean balanced accuracy over all classes.
        1) Iterate over each class present and compute the balanced accuracy over all samples using balanced_accuracy_score(...)
        2) Compute the mean score over all classes
    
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

    raise Exception('utils.metrics.compute_balanced_accuracy not implemented!') # delete me

    #####################################################################################
    # --------------------------- END YOUR IMPLEMENTATION ----------------------------- #
    #####################################################################################
    

    
    return mean_balanced_accuracy, accuracies
