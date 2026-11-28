CLASSES = ["car", "pedestrian", "cyclist"]

BDD_TO_CLASS = {"car": 0, "pedestrian": 1, "person": 1, "rider": 2}

NAME_TO_CLASS = {"car": 0, "pedestrian": 1, "person": 1, "cyclist": 2}

PROMPT_SETS = {
    "basic": [["car"], ["pedestrian"], ["cyclist"]],
    "descriptive": [["car"], ["person walking"], ["person riding a bicycle"]],
    "synonyms": [["car", "vehicle"], ["pedestrian", "person"], ["cyclist", "bicycle rider", "motorcyclist"]],
}
