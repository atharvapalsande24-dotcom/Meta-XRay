from datetime import datetime
from sqlalchemy import Column, DateTime, Float, Integer, String, Text
from .database import Base

class Dataset(Base):
    __tablename__ = "datasets"
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    path = Column(String, nullable=False)
    format = Column(String, nullable=False)
    image_count = Column(Integer, default=0)
    annotation_count = Column(Integer, default=0)
    status = Column(String, default="unknown")
    created_at = Column(DateTime, default=datetime.utcnow)

class Scan(Base):
    __tablename__ = "scans"
    id = Column(Integer, primary_key=True)
    filename = Column(String, nullable=False)
    status = Column(String, nullable=False)
    model_name = Column(String, nullable=True)
    detection_count = Column(Integer, default=0)
    unknown_count = Column(Integer, default=0)
    inference_ms = Column(Float, nullable=True)
    detections_json = Column(Text, default="[]")
    created_at = Column(DateTime, default=datetime.utcnow)

class TrainingRun(Base):
    __tablename__ = "training_runs"
    id = Column(Integer, primary_key=True)
    dataset_id = Column(Integer, nullable=True)
    architecture = Column(String, nullable=False)
    epochs = Column(Integer, default=100)
    batch_size = Column(Integer, default=16)
    image_size = Column(Integer, default=640)
    learning_rate = Column(Float, default=0.001)
    status = Column(String, default="queued")
    progress = Column(Float, default=0)
    logs = Column(Text, default="")
    checkpoint = Column(String, nullable=True)
    metrics_json = Column(Text, default="{}")
    created_at = Column(DateTime, default=datetime.utcnow)

class FewShotAdaptation(Base):
    __tablename__ = "few_shot_adaptations"
    id = Column(Integer, primary_key=True)
    base_model = Column(String, nullable=False)
    novel_class = Column(String, nullable=False)
    shots = Column(Integer, nullable=False)
    support_count = Column(Integer, default=0)
    status = Column(String, default="not_started")
    metrics_json = Column(Text, default="{}")
    created_at = Column(DateTime, default=datetime.utcnow)

class Experiment(Base):
    __tablename__ = "experiments"
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    experiment_type = Column(String, nullable=False)
    dataset_id = Column(Integer, nullable=True)
    model_name = Column(String, nullable=True)
    configuration_json = Column(Text, default="{}")
    status = Column(String, default="created")
    metrics_json = Column(Text, default="{}")
    created_at = Column(DateTime, default=datetime.utcnow)

class SystemConfiguration(Base):
    __tablename__ = "system_configuration"
    id = Column(Integer, primary_key=True)
    key = Column(String, unique=True, nullable=False)
    value = Column(Text, nullable=False)
