############################################
from .hapt_raw_transform import transform_hapt_raw, save_transformed_data, load_transformed_data, print_summary
############################################
############################################
transf=transform_hapt_raw("./transformacion_dataset/dataset", 25, 25)
output_path=save_transformed_data(transf, './transformacion_dataset/archivo_secuencias_transformed')
secuencia_transformed=load_transformed_data('./transformacion_dataset/archivo_secuencias_transformed.npz')
############################################
############################################
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import numpy as np
############################################
############################################
diccionario_actividades_agrupadas__id_nombre={
0:"STANDING",
1:"SITTING",
2:"LAYING",
3:"LOCOMOTION",
4:"POSTURAL_TRANSITION",
}
############################################
############################################
diccionario_actividades_original_a_agrupadas={
1:3,
2:3,
3:3,
4:1,
5:0,
6:2,
7:4,
8:4,
9:4,
10:4,
11:4,
12:4,
}
############################################
############################################
feature_names = tuple(
    f"{stat}_{channel}"
    for stat in("mean","std","min","max","rms")
    for channel in(
        "acc_x","acc_y","acc_z",
        "gyro_x","gyro_y","gyro_z",
    )
)
############################################
############################################
def group_activity_labels(labels):
    '''
    La función:
        1. comprueba que todos los valores pertenecen a {1,...,12}.
        2. aplica el diccionario diccionario_actividades_original_a_agrupadas.
        3. devuelve un array de la misma forma con valores en {0,1,2,3,4}.
    '''
    array=np.asarray(labels)
    ids_actividades=set(diccionario_actividades_original_a_agrupadas)
    if not (set(array).issubset(ids_actividades)):
        raise ValueError('Una de las actividades no es:', ids_actividades)
    return np.array([diccionario_actividades_original_a_agrupadas[label] for label in array])
############################################
############################################
def extract_window_features(windows):
    '''Extrae las características de las ventanas.'''
    if windows.ndim != 3 or windows.shape[2] != 6:
        raise ValueError('windows debe tener forma (n_windows, window_size, 6).')
    if not np.isfinite(windows).all():
        raise ValueError('Ha un valor negativo en windows.')
    if any(len(muestra) < 0 for ventana in windows for muestra in ventana):
        raise ValueError('Ha una muestra que mide negativo en windows.')
    means=windows.mean(axis=1)
    stds=windows.std(axis=1, ddof=0)
    minima=windows.min(axis=1)
    maxima=windows.max(axis=1)
    rms=np.sqrt(np.mean(windows ** 2, axis=1))
    return np.concatenate([means, stds, minima, maxima, rms], axis=1)
############################################
############################################
@dataclass
class HAPTFeatureSequence:
    experiment_id: int
    subject_id: int
    split: str
    block_id: int
    features: np.ndarray
    labels: np.ndarray
    original_labels: np.ndarray
    start_samples: np.ndarray
    end_samples: np.ndarray

    def __post_init__(self):
        if self.features.shape[1] != 30:
            raise ValueError('windows debe tener forma (n_windows, 30).')
        if self.labels.shape[0] != self.original_labels.shape[0] != self.start_samples.shape[0] != self.end_samples.shape[0]:
            raise ValueError('La secuencia debe medir.')
    
    @property
    def n_features(self):
        return len(self.features)

    @property
    def activity_names(self):
        return list(diccionario_actividades_agrupadas__id_nombre.values())
############################################
############################################
def transform_feature_sequence(sequence):
    '''Construye un objeto HAPTFeatureSequence.'''

    features = extract_window_features(sequence.windows)
    original_labels = sequence.labels
    labels = group_activity_labels(sequence.labels)
    
    return HAPTFeatureSequence(experiment_id=sequence.experiment_id, 
    subject_id=sequence.subject_id, split=sequence.split, block_id=sequence.block_id,
    features=features, labels=labels, original_labels=original_labels,
    start_samples=sequence.start_samples, end_samples=sequence.end_samples)
############################################
############################################
@dataclass
class HAPTFeatureData:
    train_sequences: tuple
    test_sequences: tuple
    feature_names: tuple
    grouped_activity_id_to_name: dict
    original_to_grouped_activity: dict
    window_size: int
    step_size: int
    sampling_frequency_hz: float
############################################
############################################
def transform_windows_to_features(hapt_transformed):
    '''
    La función:
        1. transforma cada secuencia de entrenamiento y cada secuencia de prueba por separado.
        2. devuelve un objeto HAPTFeatureData.
    '''
    l_train = tuple([transform_feature_sequence(secuencia) for secuencia in hapt_transformed.train_sequences])
    l_test = tuple([transform_feature_sequence(secuencia) for secuencia in hapt_transformed.test_sequences])
    return HAPTFeatureData(train_sequences=l_train, test_sequences=l_test, feature_names=tuple(feature_names), 
                           grouped_activity_id_to_name=dict(diccionario_actividades_agrupadas__id_nombre),
                           original_to_grouped_activity=dict(diccionario_actividades_original_a_agrupadas), 
                           window_size=int(hapt_transformed.window_size),
                           step_size=int(hapt_transformed.step_size),
                           sampling_frequency_hz=float(hapt_transformed.sampling_frequency_hz))
############################################
############################################
transformacion=transform_windows_to_features(transf)
############################################
############################################
def save_feature_data(data, output_path):
    '''Guarda el resultado en un fichero .npz comprimido.'''
    output_path=Path(output_path).expanduser().resolve()
    if output_path.suffix.lower() != '.npz':
        output_path=output_path.with_suffix('.npz')
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def pack(secuencias):
        return np.asarray([{
            'experiment_id': s.experiment_id, 'subject_id': s.subject_id,
            'split': s.split, 'block_id': s.block_id, 'features': s.features,
            'labels': s.labels, 'original_labels': s.original_labels, 
            'start_samples': s.start_samples, 'end_samples': s.end_samples,
        } for s in secuencias], dtype=object)

    np.savez_compressed(
        output_path,
        train_sequences=pack(data.train_sequences),
        test_sequences=pack(data.test_sequences),
        feature_names=data.feature_names,
        grouped_activity_id_to_name=np.asarray(data.grouped_activity_id_to_name, dtype=object),
        original_to_grouped_activity=np.asarray(data.original_to_grouped_activity, dtype=object),
        window_size=data.window_size, step_size=data.step_size, 
        sampling_frequency_hz=data.sampling_frequency_hz,
    )
    return output_path
############################################
############################################
output_path=save_feature_data(transformacion, './transformacion_dataset/archivo_secuencias_feature')
############################################
############################################
def load_feature_data(input_path):
    '''Carga un fichero creado con save_feature_data.'''
    with np.load(Path(input_path).expanduser().resolve(), allow_pickle=True) as stored:
        def unpack(nombre):
            resultado=[]
            for item in stored[nombre]:
                p=item.item() if hasattr(item, 'item') else item
                resultado.append(HAPTFeatureSequence(
                    int(p['experiment_id']), int(p['subject_id']), str(p['split']),
                    int(p['block_id']), np.asarray(p['features'], dtype=float),
                    np.asarray(p['labels'], dtype=int),
                    np.asarray(p['original_labels'], dtype=int),
                    np.asarray(p['start_samples'], dtype=int),
                    np.asarray(p['end_samples'], dtype=int),
                ))
            return tuple(resultado)
        return HAPTFeatureData(
            unpack('train_sequences'),
            unpack('test_sequences'),
            tuple(stored['feature_names']),
            stored['grouped_activity_id_to_name'].item(),
            stored['original_to_grouped_activity'].item(),
            int(stored['window_size']),
            int(stored['step_size']),
            float(stored['sampling_frequency_hz']), 
        )
############################################
############################################
def print_feature_summary(data):
    print("----------------------------------------------------------")
    train_sequences=data.train_sequences
    print("TRAIN")
    print("El número de secuencias es:", len(train_sequences))
    print("El número total de ventanas es:", sum([len(s.features) for s in train_sequences]))
    print("El número de sujetos presentes es:", len(list(set([s.subject_id for s in train_sequences]))))
    print("El número de experimentos presentes es:", len(list(set([s.experiment_id for s in train_sequences]))))
    print("----------------------------------------------------------")
    test_sequences=data.test_sequences
    print("TEST")
    print("El número de secuencias es:", len(test_sequences))
    print("El número total de ventanas es:", sum([len(s.features) for s in test_sequences]))
    print("El número de sujetos presentes es:", len(list(set([s.subject_id for s in test_sequences]))))
    print("El número de experimentos presentes es:", len(list(set([s.experiment_id for s in test_sequences]))))
    print("----------------------------------------------------------")