import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from monai.transforms import (
    Compose, RandFlipd, RandRotate90d,
    RandAffined, EnsureTyped
)
import matplotlib.pyplot as plt

def load_data(img_path,mask_path, crop_shape=[256, 256, 8], pad_shape=[256, 256, 16]):

    # path
    #img_path = os.path.join(r'C:\Users\f1995\Desktop\MnM2\dataset', patient_id, patient_id + '_SA_ED.nii.gz')
    #mask_path = os.path.join(r'C:\Users\f1995\Desktop\MnM2\dataset', patient_id, patient_id + '_SA_ED_gt.nii.gz')

    if (not os.path.exists(mask_path)) or (not os.path.exists(img_path)):
        print('File not found')
        return None, None

    #read img
    img = nib.load(img_path)
    mask = nib.load(mask_path)

    imgdata = img.get_fdata()
    maskdata = mask.get_fdata()

    #zoom
    x = [1.5, 1.5, 1.0]

    img_zoomdata = ndimage.zoom(imgdata, zoom=np.array(x) / np.array(img.header.get_zooms()), order=1)
    mask_zoomdata = ndimage.zoom(maskdata, zoom=np.array(x) / np.array(mask.header.get_zooms()), order=0)

    #crop
    x_center = img_zoomdata.shape[0] // 2
    y_center = img_zoomdata.shape[1] // 2
    z_center = img_zoomdata.shape[2] // 2

    start_x = x_center - crop_shape[0] // 2
    end_x   = start_x + crop_shape[0]

    start_y = y_center - crop_shape[1] // 2
    end_y   = start_y + crop_shape[1]

    start_z = z_center - crop_shape[2] // 2
    end_z   = start_z + crop_shape[2]

    cropped_img = img_zoomdata[start_x:end_x, start_y:end_y, start_z:end_z]
    cropped_mask = mask_zoomdata[start_x:end_x, start_y:end_y, start_z:end_z]

    #pad
    pad_x_before = (pad_shape[0] - cropped_img.shape[0]) // 2
    pad_x_after  = pad_shape[0] - cropped_img.shape[0] - pad_x_before

    pad_y_before = (pad_shape[1] - cropped_img.shape[1]) // 2
    pad_y_after  = pad_shape[1] - cropped_img.shape[1] - pad_y_before

    pad_z_before = (pad_shape[2] - cropped_img.shape[2]) // 2
    pad_z_after  = pad_shape[2] - cropped_img.shape[2] - pad_z_before

    padding = (
        (pad_x_before, pad_x_after),
        (pad_y_before, pad_y_after),
        (pad_z_before, pad_z_after)
    )

    pad_img = np.pad(cropped_img, padding, mode='constant')
    pad_mask = np.pad(cropped_mask, padding, mode='constant')

    #augmentation
    pad_img = pad_img[None, :, :, :]
    pad_mask = pad_mask[None, :, :, :]

    augment = Compose([
        RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
    ])

    data_dict = {'image': pad_img, 'label': pad_mask}
    aug_data = augment(data_dict)

    im = aug_data["image"][0]
    ma = aug_data["label"][0]

    #normalization
    p1, p99 = np.quantile(im, 0.01), np.quantile(im, 0.99)
    im = (im - p1) / (p99 - p1)

    ma = ma.astype(np.float32)
    # print(ma.shape,im.shape )
    # print(ma[:,:,7])
    return im, ma

def main():
    img_path='/Users/f111f/Desktop/MnM2/dataset/117/117_SA_ED.nii.gz'
    mask_path='/Users/f111f/Desktop/MnM2/dataset/117/117_SA_ED_gt.nii.gz'
    image, mask = load_data(img_path,mask_path)
    # print(f"img_shape: {image.shape}")
    # print(f"mask_shape: {mask.shape}")

if __name__ == "__main__":
    main()
