"""Exact custom layers from Advanced_Pipeline_New_(1)(1).ipynb, cells 42 and 51."""
import tensorflow as tf
from tensorflow.keras import layers

@tf.keras.utils.register_keras_serializable(package="skinapp")
class RandomErasing(layers.Layer):
    def __init__(self, probability=0.25, area=(0.02, 0.15), **kwargs):
        super().__init__(**kwargs)
        self.probability = probability
        self.area = area

    def call(self, inputs, training=False):
        if not training:
            return inputs
        shape = tf.shape(inputs)
        batch, height, width = shape[0], shape[1], shape[2]
        fh = tf.random.uniform([], self.area[0], self.area[1])
        patch_h = tf.cast(tf.sqrt(fh) * tf.cast(height, tf.float32), tf.int32)
        patch_w = tf.cast(tf.sqrt(fh) * tf.cast(width, tf.float32), tf.int32)
        top = tf.random.uniform([], 0, tf.maximum(height - patch_h, 1), dtype=tf.int32)
        left = tf.random.uniform([], 0, tf.maximum(width - patch_w, 1), dtype=tf.int32)
        pad = tf.ones([patch_h, patch_w], dtype=inputs.dtype)
        mask = 1.0 - tf.pad(pad, [[top, height - top - patch_h], [left, width - left - patch_w]])
        mask = tf.reshape(mask, [1, height, width, 1])
        keep = tf.cast(tf.random.uniform([batch, 1, 1, 1]) > self.probability, inputs.dtype)
        return inputs * (keep + (1.0 - keep) * mask)

    def get_config(self):
        config = super().get_config()
        config.update({"probability": self.probability, "area": self.area})
        return config

@tf.keras.utils.register_keras_serializable(package="skinapp")
class Preprocess(layers.Layer):
    def __init__(self, mode="tf", **kwargs):
        kwargs.setdefault("dtype", "float32")
        super().__init__(**kwargs)
        self.mode = mode

    def call(self, inputs):
        x = tf.cast(inputs, tf.float32)
        if self.mode == "tf":
            return x / 127.5 - 1.0
        if self.mode == "torch":
            x = x / 255.0
            mean = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
            std = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)
            return (x - mean) / std
        if self.mode == "caffe":
            x = x[..., ::-1]
            mean = tf.constant([103.939, 116.779, 123.68], dtype=tf.float32)
            return x - mean
        return x

    def get_config(self):
        config = super().get_config()
        config.update({"mode": self.mode})
        return config

CUSTOM_OBJECTS = {"Preprocess": Preprocess, "skinapp>Preprocess": Preprocess, "RandomErasing": RandomErasing, "skinapp>RandomErasing": RandomErasing}
