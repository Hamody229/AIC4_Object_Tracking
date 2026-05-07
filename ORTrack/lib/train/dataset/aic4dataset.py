import os
import glob
import hashlib
import torch
from lib.train.dataset.base_video_dataset import BaseVideoDataset
from lib.train.data.image_loader import jpeg4py_loader_w_failsafe


class AIC4Dataset(BaseVideoDataset):
    """
    AIC-4 competition dataset.

    Disk layout (produced by the notebook's extraction cell):
        root/
            anno/
                <seq_name>.txt   -- one bbox per line: x,y,w,h
            data_seq/
                <seq_name>/
                    000001.jpg
                    000002.jpg
                    ...
    """

    def __init__(self, root, split='train', image_loader=jpeg4py_loader_w_failsafe):
        super().__init__('AIC4', root, image_loader)

        self.anno_dir = os.path.join(root, 'anno')
        self.data_dir = os.path.join(root, 'data_seq')

        # Build sequence list: only keep sequences that have BOTH a folder AND an annotation
        all_annos = {f.replace('.txt', '') for f in os.listdir(self.anno_dir) if f.endswith('.txt')}
        all_seqs  = {d for d in os.listdir(self.data_dir) if os.path.isdir(os.path.join(self.data_dir, d))}
        all_sequences = sorted(all_annos & all_seqs)

        # Deterministic 90/10 train/val split based on sequence name hash
        # MD5 hash ensures same sequences always go to same split, regardless of order
        if split == 'train':
            self.sequence_list = [s for s in all_sequences
                                  if int(hashlib.md5(s.encode()).hexdigest(), 16) % 10 != 0]
        elif split == 'val':
            self.sequence_list = [s for s in all_sequences
                                  if int(hashlib.md5(s.encode()).hexdigest(), 16) % 10 == 0]
        else:
            raise ValueError(f"split must be 'train' or 'val', got '{split}'")

        print(f"AIC4Dataset split='{split}': {len(self.sequence_list)} sequences")

        # Cache frame paths per sequence (list-of-paths, built lazily)
        self._frame_cache = {}

    def get_name(self):
        return 'AIC4'

    def get_num_sequences(self):
        return len(self.sequence_list)

    # ── internal helpers ───────────────────────────────────────────────────────

    def _frame_paths(self, seq_name):
        if seq_name not in self._frame_cache:
            d = os.path.join(self.data_dir, seq_name)
            paths = sorted(glob.glob(os.path.join(d, '*.jpg')))
            if not paths:
                paths = sorted(glob.glob(os.path.join(d, '*.png')))
            self._frame_cache[seq_name] = paths
        return self._frame_cache[seq_name]

    def _load_bbox(self, seq_name):
        anno_path = os.path.join(self.anno_dir, seq_name + '.txt')
        rows = []
        with open(anno_path, 'r') as f:
            for line in f:
                line = line.strip().replace(',', ' ')
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 4:
                    continue
                try:
                    x, y, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
                except ValueError:
                    continue
                rows.append([x, y, w, h])
        if not rows:
            return torch.zeros((0, 4), dtype=torch.float32)
        return torch.tensor(rows, dtype=torch.float32)

    # ── public API required by TrackingSampler ─────────────────────────────────

    def get_sequence_info(self, seq_id):
        seq_name = self.sequence_list[seq_id]

        bbox       = self._load_bbox(seq_name)
        frame_list = self._frame_paths(seq_name)
        n_frames   = len(frame_list)

        # Reconcile annotation length vs frame count
        n_anno = bbox.shape[0]
        n = min(n_frames, n_anno) if n_anno > 0 else n_frames
        if n_anno > 0:
            bbox = bbox[:n]

        if n == 0 or n_anno == 0:
            # Fallback: all frames visible with zero bbox (sampler will skip via visible count)
            bbox    = torch.zeros((n_frames, 4), dtype=torch.float32)
            valid   = torch.zeros(n_frames, dtype=torch.bool)
            visible = torch.zeros(n_frames, dtype=torch.uint8)
        else:
            # Valid = box has positive width AND height
            valid = (bbox[:, 2] > 0) & (bbox[:, 3] > 0)   # BoolTensor, shape [n]
            visible = valid.byte()                          # uint8, required by sampler

            # Pad if frames > annotations (rare but safe)
            if n < n_frames:
                pad = n_frames - n
                bbox    = torch.cat([bbox,    torch.zeros(pad, 4, dtype=torch.float32)], dim=0)
                valid   = torch.cat([valid,   torch.zeros(pad, dtype=torch.bool)],       dim=0)
                visible = torch.cat([visible, torch.zeros(pad, dtype=torch.uint8)],      dim=0)

        return {'bbox': bbox, 'valid': valid, 'visible': visible}

    def get_frames(self, seq_id, frame_ids, anno=None):
        """
        Returns exactly what TrackingSampler expects:
            frames   : list of np.ndarray images (H, W, 3)
            anno_dict: dict with key 'bbox' → list of tensors, one per frame_id
            meta     : dict with key 'object_class_name'
        """
        seq_name   = self.sequence_list[seq_id]
        frame_list = self._frame_paths(seq_name)

        if anno is None:
            anno = self.get_sequence_info(seq_id)

        bbox_tensor = anno['bbox']            # shape [N, 4]
        n_total     = bbox_tensor.shape[0]

        frames    = []
        bbox_list = []

        for fid in frame_ids:
            # Clamp frame index to what exists on disk
            safe_fid = min(fid, len(frame_list) - 1)
            frames.append(self.image_loader(frame_list[safe_fid]))

            # Clamp bbox index to annotation length
            safe_aid = min(fid, n_total - 1)
            bbox_list.append(bbox_tensor[safe_aid].clone())

        # anno_dict must be a dict of lists (one element per frame_id)
        anno_dict = {'bbox': bbox_list}

        meta = {'object_class_name': None}

        return frames, anno_dict, meta