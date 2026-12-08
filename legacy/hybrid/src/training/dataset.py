import os
import pandas as pd
import numpy as np
import torch
import re
from torch.utils.data import Dataset, DataLoader

def get_experiment_name(basename):
    return re.sub(r'_(?:N_)?(?:NN_)?(?:A|H|P)[12].*', '', basename)

def get_sensor_number(basename):
    match = re.search(r'(?:A|H|P)([12])', basename)
    if match:
        return match.group(1)
    return '1'

class LeakDataset(Dataset):
    def __init__(self, metadata_path, processed_dir, sensor_type='all', split=None, transform=None, use_pressure=False):
        self.processed_dir = processed_dir
        self.transform = transform
        self.sensor_type = sensor_type
        self.split = split
        self.use_pressure = use_pressure
        
        print("Building dataset, reading metadata...")
        
        split_info_path = metadata_path.replace('metadata.csv', 'split_info.csv')
        if os.path.exists(split_info_path):
            df = pd.read_csv(split_info_path)
            if split:
                df = df[df['split'] == split].reset_index(drop=True)
        else:
            df = pd.read_csv(metadata_path)
            valid_paths = df['file_path'].apply(lambda p: ('Accelerometer' in p) or ('Hydrophone' in p) or ('Dynamic Pressure Sensor' in p))
            df = df[valid_paths].reset_index(drop=True)
            
        self.samples = []
        
        if sensor_type != 'all':
            df = df[df['sensor_type'] == sensor_type].reset_index(drop=True)
            for idx, row in df.iterrows():
                base_name = os.path.basename(row['file_path'])
                npy_path = os.path.join(processed_dir, f"{os.path.splitext(base_name)[0]}.npy")
                if not os.path.exists(npy_path): continue
                
                try:
                    data = np.load(npy_path, mmap_mode='r')
                    for w_idx in range(data.shape[0]):
                        self.samples.append({
                            'path': npy_path,
                            'w_idx': w_idx,
                            'label': int(row['label'])
                        })
                except:
                    pass
        else:
            # HYBRID SYNCHRONISATION: pair the sound and vibration files of the same experiment
            df['exp_name'] = df['file_path'].apply(lambda x: get_experiment_name(os.path.basename(x)))
            df['sensor_num'] = df['file_path'].apply(lambda x: get_sensor_number(os.path.basename(x)))
            
            grouped = df.groupby(['exp_name', 'sensor_num'])
            for (exp, snum), group in grouped:
                hydro = group[group['sensor_type'] == 'hydrophone']
                accel = group[group['sensor_type'] == 'accelerometer']

                if not hydro.empty and not accel.empty:
                    h_path = os.path.join(processed_dir, f"{os.path.splitext(os.path.basename(hydro.iloc[0]['file_path']))[0]}.npy")
                    a_path = os.path.join(processed_dir, f"{os.path.splitext(os.path.basename(accel.iloc[0]['file_path']))[0]}.npy")

                    if use_pressure:
                        pres = group[group['sensor_type'] == 'pressure']
                        if pres.empty:
                            continue
                        p_path = os.path.join(processed_dir, f"{os.path.splitext(os.path.basename(pres.iloc[0]['file_path']))[0]}.npy")
                        if not os.path.exists(p_path):
                            continue
                    else:
                        p_path = None

                    if os.path.exists(h_path) and os.path.exists(a_path):
                        try:
                            h_data = np.load(h_path, mmap_mode='r')
                            a_data = np.load(a_path, mmap_mode='r')
                            if use_pressure:
                                p_data = np.load(p_path, mmap_mode='r')
                                num_windows = min(h_data.shape[0], a_data.shape[0], p_data.shape[0])
                            else:
                                num_windows = min(h_data.shape[0], a_data.shape[0])
                            label = int(hydro.iloc[0]['label'])

                            for w_idx in range(num_windows):
                                self.samples.append({
                                    'h_path': h_path,
                                    'a_path': a_path,
                                    'p_path': p_path,
                                    'w_idx': w_idx,
                                    'label': label
                                })
                        except:
                            pass
        
        print(f"Dataset ready: {len(self.samples)} sub-samples (windows) found.")

    def __len__(self):
        return len(self.samples)

    def _augment_data(self, tensor_data, is_acoustic):
        # 1. time shift
        shift_amount = int(tensor_data.shape[-1] * (np.random.rand() * 0.4 - 0.2)) # shift by -20 % to +20 %
        tensor_data = torch.roll(tensor_data, shifts=shift_amount, dims=-1)
        
        # 2. synthetic white noise
        noise_level = 0.02 if is_acoustic else 0.05
        noise = torch.randn_like(tensor_data) * noise_level
        tensor_data = tensor_data + noise
        
        # for acoustic input, clip noise that leaves [0, 1]
        if is_acoustic:
            tensor_data = torch.clamp(tensor_data, 0.0, 1.0)
            
        return tensor_data

    def _load_and_process(self, path, w_idx, is_acoustic):
        data = np.load(path, mmap_mode='r')
        window_data = np.array(data[w_idx])
        tensor_data = torch.from_numpy(window_data).float()
        
        if self.transform:
            tensor_data = self.transform(tensor_data)
            
        if is_acoustic:
            # MIN-MAX NORMALISATION to [0, 1] (essential for the CNN)
            t_min = tensor_data.min()
            t_max = tensor_data.max()
            if t_max - t_min > 1e-8:
                tensor_data = (tensor_data - t_min) / (t_max - t_min)
            
            if len(tensor_data.shape) == 2:
                tensor_data = tensor_data.unsqueeze(0)
                
        # augmentation is applied only to the training set, with probability 0.5
        if self.split == 'train' and torch.rand(1).item() < 0.5:
            tensor_data = self._augment_data(tensor_data, is_acoustic)
        
        return tensor_data

    def __getitem__(self, idx):
        s = self.samples[idx]
        label = torch.tensor(s['label'], dtype=torch.float32)
        
        if self.sensor_type == 'all':
            acoustic = self._load_and_process(s['h_path'], s['w_idx'], is_acoustic=True)
            ts_a = self._load_and_process(s['a_path'], s['w_idx'], is_acoustic=False)
            if self.use_pressure and s.get('p_path') is not None:
                ts_p = self._load_and_process(s['p_path'], s['w_idx'], is_acoustic=False)
                # (Seq,) + (Seq,) -> (Seq, 2)
                ts = torch.stack([ts_a, ts_p], dim=-1)
            else:
                ts = ts_a
            return (acoustic, ts), label
        else:
            is_acoustic = (self.sensor_type == 'hydrophone')
            data = self._load_and_process(s['path'], s['w_idx'], is_acoustic=is_acoustic)
            return data, label

def get_dataloaders(metadata_path, processed_dir, batch_size=32, sensor_type='all', num_workers=0, use_pressure=False):
    split_info_path = metadata_path.replace('metadata.csv', 'split_info.csv')

    if os.path.exists(split_info_path):
        train_dataset = LeakDataset(metadata_path, processed_dir, sensor_type, split='train', use_pressure=use_pressure)
        val_dataset = LeakDataset(metadata_path, processed_dir, sensor_type, split='val', use_pressure=use_pressure)
        
        from torch.utils.data import WeightedRandomSampler
        
        # count class frequencies
        class_counts = {0: 0, 1: 0}
        for s in train_dataset.samples:
            class_counts[int(s['label'])] += 1
            
        print(f"Original class distribution of the training set: {class_counts}")
            
        # weight for every sample
        weights = []
        for s in train_dataset.samples:
            label = int(s['label'])
            weight = 1.0 / class_counts[label] if class_counts[label] > 0 else 0
            weights.append(weight)
            
        # build the sampler (used instead of shuffle=True)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        return train_loader, val_loader
    else:
        dataset = LeakDataset(metadata_path, processed_dir, sensor_type)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        return loader
