import torch
import clip
from PIL import Image
import numpy as np

class CLIPGrounding:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        print(f"CLIP loaded on {self.device}")

    def score_frame(self, rgb_frame, instruction):
        """
        Score how well the current RGB frame matches the instruction.
        rgb_frame: (H, W, 4) numpy array from habitat (RGBA)
        instruction: string like "go to the kitchen"
        Returns: float score (higher = better match)
        """
        # convert RGBA -> RGB -> PIL
        img = Image.fromarray(rgb_frame[:, :, :3])
        image_input = self.preprocess(img).unsqueeze(0).to(self.device)

        text_input = clip.tokenize([instruction]).to(self.device)

        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            text_features = self.model.encode_text(text_input)

            # cosine similarity
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            score = (image_features @ text_features.T).item()

        return score

    def is_goal_reached(self, rgb_frame, instruction, threshold=0.25):
        """Returns True if current view matches instruction well enough."""
        score = self.score_frame(rgb_frame, instruction)
        return score >= threshold, score
