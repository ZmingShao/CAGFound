import os
import random

import numpy as np
import pydicom
import torch
from PIL import Image
from torchvision import transforms

from .loader import get_image_loader, get_video_loader
from .masking_generator import (
    RunningCellMaskingGenerator,
    TubeMaskingGenerator,
)
from .transforms import (
    GroupScale,
    GroupNormalize,
    Stack,
    ToTorchFormatTensor,
)


class DataAugmentation(object):

    def __init__(self, args):
        self.input_mean = [0.485, 0.456, 0.406]
        self.input_std = [0.229, 0.224, 0.225]
        div = True
        roll = False
        normalize = GroupNormalize(self.input_mean, self.input_std)
        self.train_augmentation = GroupScale(args.input_size)
        self.transform = transforms.Compose([
            self.train_augmentation,
            Stack(roll=roll),
            ToTorchFormatTensor(div=div),
            normalize,
        ])
        if args.mask_type == 'tube':
            self.encoder_mask_map_generator = TubeMaskingGenerator(
                args.window_size, args.mask_ratio)
        else:
            raise NotImplementedError(
                'Unsupported encoder masking strategy type.')
        if args.decoder_mask_ratio > 0.:
            if args.decoder_mask_type == 'run_cell':
                self.decoder_mask_map_generator = RunningCellMaskingGenerator(
                    args.window_size, args.decoder_mask_ratio)
            else:
                raise NotImplementedError(
                    'Unsupported decoder masking strategy type.')

    def __call__(self, images):
        process_data, _ = self.transform(images)
        encoder_mask_map = self.encoder_mask_map_generator()
        if hasattr(self, 'decoder_mask_map_generator'):
            decoder_mask_map = self.decoder_mask_map_generator()
        else:
            decoder_mask_map = 1 - encoder_mask_map
        return process_data, encoder_mask_map, decoder_mask_map

    def __repr__(self):
        repr = "(DataAugmentation,\n"
        repr += "  transform = %s,\n" % str(self.transform)
        repr += "  Encoder Masking Generator = %s,\n" % str(
            self.encoder_mask_map_generator)
        if hasattr(self, 'decoder_mask_map_generator'):
            repr += "  Decoder Masking Generator = %s,\n" % str(
                self.decoder_mask_map_generator)
        else:
            repr += "  Do not use decoder masking,\n"
        repr += ")"
        return repr


class CAGPretrainDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root,
        setting,
        name_pattern='img_{:05}.jpg',
        new_length=1,
        new_step=1,
        transform=None,
        temporal_jitter=False,
        lazy_init=False,
        num_sample=1,
        debug=False, 
    ):

        super(CAGPretrainDataset, self).__init__()
        self.root = root
        self.setting = setting
        self.num_segments = num_sample
        self.new_length = new_length
        self.new_step = new_step
        self.skip_length = self.new_length * self.new_step
        self.temporal_jitter = temporal_jitter
        self.name_pattern = name_pattern
        self.transform = transform
        self.lazy_init = lazy_init
        self.debug = debug
        
        self.image_loader = get_image_loader()

        if not self.lazy_init:
            self.clips = self._make_dataset(root, setting)
            if len(self.clips) == 0:
                raise (
                    RuntimeError("Found 0 video clips in subfolders of: " +
                                 root + "\n"
                                 "Check your data directory (opt.data-dir)."))

    def __getitem__(self, index):
        try:
            video_name, start_idx, total_frame = self.clips[index]

            frames = None
            if total_frame < 0:
                frames = pydicom.dcmread(video_name).pixel_array
                assert frames.ndim == 3, "DICOM frames should be 3D (T, H, W)"
                assert frames.shape[-2] == frames.shape[-1], "DICOM frames should be square (H, W)"
                frames = np.broadcast_to(frames[..., np.newaxis], (*frames.shape, 3))
                if frames.dtype != np.uint8:
                    frames = np.uint8(
                        (frames - frames.min()) / (frames.max() - frames.min()) * 255
                    )
                total_frame = len(frames)

            segment_indices, skip_offsets = self._sample_train_indices(
                total_frame)
            frame_id_list = self.get_frame_id_list(total_frame,
                                                    segment_indices,
                                                    skip_offsets)

            images = []
            process_data_list = []
            encoder_mask_list = []
            decoder_mask_list = []
            for i, seg_frame_id_list in enumerate(frame_id_list):
                if i == 0 or seg_frame_id_list[0] != frame_id_list[i-1][0]:
                    images = []
                    for idx in seg_frame_id_list:
                        if frames is not None:
                            img = frames[idx + start_idx]
                        else:
                            fname_tmpl = self.name_pattern
                            frame_fname = '_'.join(
                                [video_name, fname_tmpl.format(idx + start_idx)])
                            img = self.image_loader(frame_fname)
                        img = Image.fromarray(img)
                        images.append(img)

                if self.debug:
                    return frame_id_list, images

                process_data, encoder_mask, decoder_mask = self.transform(
                    (images, None))
                process_data = process_data.view(
                    (self.new_length, 3) + process_data.size()[-2:]).transpose(
                        0, 1)
                process_data_list.append(process_data)
                encoder_mask_list.append(encoder_mask)
                decoder_mask_list.append(decoder_mask)
            return process_data_list, encoder_mask_list, decoder_mask_list

        except Exception as e:
            print("Failed to load video from {} with error {}".format(
                video_name, e))
            index = random.randint(0, len(self.clips) - 1)
            return self.__getitem__(index)

    def __len__(self):
        return len(self.clips)

    def _make_dataset(self, root, setting):
        if not os.path.exists(setting):
            raise (RuntimeError(
                "Setting file %s doesn't exist. Check opt.train-list and opt.val-list. "
                % (setting)))
        clips = []
        with open(setting) as split_f:
            data = split_f.readlines()
            for line in data:
                line_info = line.split(',')
                # line format: video_path, video_duration, video_label
                if len(line_info) < 2:
                    raise (RuntimeError(
                        'Video input format is not correct, missing one or more element. %s'
                        % line))
                clip_path = os.path.join(root, line_info[0])
                start_idx = int(line_info[1])
                total_frame = int(line_info[2])
                item = (clip_path, start_idx, total_frame)
                clips.append(item)
        return clips

    def _sample_train_indices(self, num_frames):
        average_duration = (num_frames - self.skip_length +
                            1) // self.num_segments
        if average_duration > 0:
            offsets = np.multiply(
                list(range(self.num_segments)), average_duration)
            offsets = offsets + np.random.randint(
                average_duration, size=self.num_segments)
        elif num_frames > max(self.num_segments, self.skip_length):
            offsets = np.sort(
                np.random.randint(
                    num_frames - self.skip_length + 1, size=self.num_segments))
        else:
            offsets = np.zeros((self.num_segments, ))

        if self.temporal_jitter:
            skip_offsets = np.random.randint(
                self.new_step, size=self.skip_length // self.new_step)
        else:
            skip_offsets = np.zeros(
                self.skip_length // self.new_step, dtype=int)
        return offsets + 1, skip_offsets

    def get_frame_id_list(self, duration, indices, skip_offsets):
        frame_id_list = []
        for seg_ind in indices:
            offset = int(seg_ind)
            seg_frame_id_list = []
            for i, _ in enumerate(range(0, self.skip_length, self.new_step)):
                if offset + skip_offsets[i] <= duration:
                    frame_id = offset + skip_offsets[i] - 1
                else:
                    frame_id = offset - 1
                seg_frame_id_list.append(frame_id)
                if offset + self.new_step < duration:
                    offset += self.new_step
            frame_id_list.append(seg_frame_id_list)
        return frame_id_list
