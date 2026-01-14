from roboflow import Roboflow

rf = Roboflow(api_key="mFXWluUFoxN31CJanvfK")
project = rf.workspace("bentuk-benda").project("10.encumbered-user-kfnyh")
dataset = project.version(1).download("yolov8", location="dataset")
