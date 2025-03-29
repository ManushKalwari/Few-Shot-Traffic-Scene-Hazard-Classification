import json
from os import listdir
from os.path import isfile, join
import numpy as np
import os
import torch
from PIL import Image
import numpy as np
import torch




def load_image_data(image_dir):
    """
    Load list of all image filenames
    
    args:
        image_dir: String of the path to the images.
            The images should have been stored in the sub-folder of data/ folder in the root directory of this assignment repository: data/2ndFloorData/images.
    
    returns:
        all_image_files: List of strings containing the filename of each images of our dataset.
    
    """
    
    all_image_files = []
    
    #####################################################################################
    # --------------------------- YOUR IMPLEMENTATION HERE ---------------------------- #
    #####################################################################################
    # check if the image dir is a valid path 
    try:
        if os.path.exists(image_dir):
            filename = os.listdir(image_dir)
            filenames_no_ext = [f.replace(".jpg", "") for f in filename]
            all_image_files.append(filenames_no_ext)
            
    except NotADirectoryError:
        raise NotADirectoryError("Your image directory is invalid. Please check again!")


    #####################################################################################
    # --------------------------- END YOUR IMPLEMENTATION ----------------------------- #
    #####################################################################################
    
    
    return all_image_files


def load_labels_and_classes(label_dir, classes_dir):
    """
    Load labels and classes from json files
    
    args: 
        label_dir: String of the path to the labels json file.
        classes_dir: String of the path to the classes json file.
    
    returns: 
        labels: Dict of labels for each image.
        classes: Dict of class label (number) and class name pairs.
    """
    
    labels = None
    classes = None
    
    #####################################################################################
    # --------------------------- YOUR IMPLEMENTATION HERE ---------------------------- #
    #####################################################################################
    if os.path.exists(label_dir) and os.path.exists(classes_dir):
        try:
            with open(label_dir, 'r') as file:
                labels = json.load(file) # load json file
                
            with open(classes_dir, 'r') as file: 
                classes = json.load(file) # load json file
                
        except FileNotFoundError:
            raise FileNotFoundError
        
        except Exception as e:
            print("Unexpected error:", e)
            
    else:
        print(f"Input path for label or classes are not found! Check again!")

    #####################################################################################
    # --------------------------- END YOUR IMPLEMENTATION ----------------------------- #
    #####################################################################################
    
    return labels, classes


def split_images_into_train_test(all_image_files, labels):
    """
    Split dataset into train and test images based on which image has labels or not.
    
    args:
        all_image_files: List of all images in our dataset (each element in the list is a filename of the image itself).
        labels: Dict with training set image filename as keys, and classes present in each image as values. 
    returns:
        train_images: List of images (image filename) with labels (100 images).
        test_images: List of images (image filename) without labels  (902 images).
    """
    
    train_images = []
    test_images = []
    
    #####################################################################################
    # --------------------------- YOUR IMPLEMENTATION HERE ---------------------------- #
    #####################################################################################
    labeled_filenames = list(labels.keys())
    
    for filename in all_image_files: # iter thru filename
        for i in filename: # this is just how the data format 
            if i in labeled_filenames:
                train_images.append(i)
                
            else: # unlabeled 
                test_images.append(i)
                
    # print len
    # print(len(train_images))
    # print(len(test_images))
    #####################################################################################
    # --------------------------- END YOUR IMPLEMENTATION ----------------------------- #
    #####################################################################################


    return train_images, test_images


def load_image(image_directory, image_filename):
    """
    Load a given image.
    
    args: 
        root_dir: String of image directory.
        image_filename: String of image filename to be loaded.
    returns:
        image_source: Numpy array representation of the image
        img_fn: String of the image filename without .jpg.
    """
    
    img_path = f'{image_directory}/{image_filename}.jpg'
    image_source = cv2.imread(img_path)
    image_source = cv2.cvtColor(image_source, cv2.COLOR_BGR2RGB)[300:, 760:, :]
    
    img_fn = image_filename.split('.')[0]
    
    return image_source, img_fn


def convert_labels_to_multi_hot_encoding(labels, classes):
    """
    Convert a dict of image_filname: {img_nr, class_labels} to multi-hot encoding array
    of size (N, n_classes), where N is the number of samples in labels (length of labels)
    and n_classes is the number of classes.
    
    Note that each element in the multi-hot encoding can only take on values {0,1} 
    depending on whether the class is present in the sample or not. 
    Also note that each row represents one sample, and that, unlike one-hot encoding, several elements in the row can be 1 in our multi-hot encoding. 
    
    args:
        labels: Dict with image filename as keys, and classes present in each image as values.
        classes: Dict of class label (number) and class name pairs.
    returns:
        labels_multi_hot: NumPy array of shape (N, n_classes) representing multi-hot encoding (or binary encoding for multi-label classification).
    """
    
    num_samples = len(labels)
    num_classes = len(classes)
    
    labels_multi_hot = None
    
    #####################################################################################
    # --------------------------- YOUR IMPLEMENTATION HERE ---------------------------- #
    #####################################################################################
    # initiate an empty array with the size num_smaples * num_classes 
    labels_multi_hot = np.zeros((num_samples, num_classes))
    
    # convert dict keys to a list 
    filenames = list(labels.keys())
    
    print(labels_multi_hot.shape)
    
    for i, filename in enumerate(filenames):
        for classid in labels[filename]['labels']:
            labels_multi_hot[i, classid] = 1
    
    

    #####################################################################################
    # --------------------------- END YOUR IMPLEMENTATION ----------------------------- #
    #####################################################################################

    
    return labels_multi_hot
            
            
def sort_labels(labels):
    """
    Convert to dict items and sort by image_nr
    """
    
    sorted_dict = dict(sorted(
        labels.items(), 
        key=lambda x: x[1]['image_nr']
    ))
    
    return sorted_dict