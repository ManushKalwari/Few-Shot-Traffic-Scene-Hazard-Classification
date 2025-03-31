## Helper functions for model and pipeline training
import cv2
import numpy as np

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
            
def sort_labels(labels):
    """
    Convert to dict items and sort by image_nr
    """
    
    sorted_dict = dict(sorted(
        labels.items(), 
        key=lambda x: x[1]['image_nr']
    ))
    
    return sorted_dict