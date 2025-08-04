from transformers.cache_utils import Cache

class MolaCache(Cache):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
