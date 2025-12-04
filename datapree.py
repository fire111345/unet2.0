import os
import numpy as np

# path
dataset_path =dataset_path = r"C:\Users\f1995\Desktop\MnM2\dataset"

# listdir
patient_list = [name for name in os.listdir(dataset_path) 
                if os.path.isdir(os.path.join(dataset_path, name))]
# randome
all_indices = np.random.permutation(len(patient_list))
print(len(patient_list))

train_indices = all_indices[:60]    
val_indices = all_indices[60:75]    
test_indices = all_indices[75:95]   
print(f"train: {len(train_indices)}")
print(f"val: {len(val_indices)} ")
print(f"test: {len(test_indices)} ")


def create_file_list(patient_list, indices, filename):
    with open(filename, 'w') as f:
        for idx in indices:
            patient_id = patient_list[idx]
            patient_folder = os.path.join(dataset_path, patient_id)
            
            image_file_ED = f"{patient_id}_SA_ED.nii.gz"
            #mask_file_ED  = f"{patient_id}_SA_ED_gt.nii.gz"
            image_file_ES = f"{patient_id}_SA_ES.nii.gz"
            #mask_file_ES  = f"{patient_id}_SA_ES_gt.nii.gz"


            image_path_ED = os.path.join(patient_folder, image_file_ED)
            #mask_path_ED  = os.path.join(patient_folder, mask_file_ED)

            if os.path.exists(image_path_ED):
                f.write(f"{image_path_ED}\n")
            else:
                print("mistake in", patient_id, "ED")

            image_path_ES = os.path.join(patient_folder, image_file_ES)
            #mask_path_ES  = os.path.join(patient_folder, mask_file_ES)

            if os.path.exists(image_path_ES):
                f.write(f"{image_path_ES}\n")
            else:
                print("mistake in", patient_id, "ES")

# make file 
create_file_list(patient_list, train_indices, 'trainfile.txt')
create_file_list(patient_list, val_indices, 'validationfile.txt')
create_file_list(patient_list, test_indices, 'testfile.txt')
