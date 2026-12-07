############################################
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import json
import pickle

import numpy as np
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
)
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.preprocessing import StandardScaler

from .hapt_feature_transform import (
    diccionario_actividades_agrupadas__id_nombre,
    feature_names,
    HAPTFeatureSequence,
    HAPTFeatureData,
    load_feature_data,
)
############################################
############################################
secuencia_feature=load_feature_data('./transformacion_dataset/archivo_secuencias_feature.npz')
############################################
############################################
ScalarMethod = ["lda", "nca"]
############################################
############################################
@dataclass
class HAPTScalarSequence:
    experiment_id: int
    subject_id: int
    split: str
    block_id: int
    observations: np.ndarray
    labels: np.ndarray
    original_labels: np.ndarray
    start_samples: np.ndarray
    end_samples: np.ndarray

    def __post_init__(self):
        if self.observations.ndim != 1:
            raise ValueError('observations debe tener forma (n_windows,).')
        n = len(self.observations)
        if any(
            len(v) != n
            for v in (
                self.labels,
                self.original_labels,
                self.start_samples,
                self.end_samples,
            )
        ):
            raise ValueError('Todas las secuencias deben tener la misma longitud.')
    
    @property
    def n_observations(self):
        return len(self.observations)

    @property
    def activity_names(self):
        return list(diccionario_actividades_agrupadas__id_nombre.values())
############################################
############################################
class HAPTScalarTransformer:
    def __init__(
        self,
        method="lda",
        *,
        random_state=0,
        max_iter=200,
        tol=1e-5,
        nca_init="auto",
    ):
        '''La clase encapsula:
            1. un objeto StandardScaler.
            2. un reductor LDA o NCA.
            3. una marca is_fitted.
            4. las clases observadas en entrenamiento.'''
        if method not in ScalarMethod:
            raise ValueError("El método debe estar en:", ScalarMethod)
        if max_iter<=0:
            raise ValueError("Las iteraciones deben de ser mayores que 0.")
        if tol<=0:
            raise ValueError("La tolerancia debe ser mayor que 0.")

        self.method=method

        def _build_reducer(method):
            '''Devuelve:
                una instancia de LinearDiscriminantAnalysis(n_components=1) si el método es "lda".
                una instancia de NeighborhoodComponentsAnalysis(n_components=1) si el método es "nca".'''
            if self.method=="lda":
                return LinearDiscriminantAnalysis(n_components=1)
            if self.method=="nca":
                return NeighborhoodComponentsAnalysis(n_components=1)
        
        self.scaler=StandardScaler()
        self.reductor=_build_reducer(self.method)
        
        self.scaler_mean_=None
        self.scaler_scale_=None
        self.projection_vector_=None
        
        self.is_fitted=False
        self.lista_clases_observadas_entrenamiento=[]

    def fit(self, X_train, y_train):
        '''El método:
            1. ajusta el escalador con X_train.
            2. estandariza X_train.
            3. ajusta el reductor con los datos estandarizados y con y_train.
            4. almacena las clases presentes.
            5. marca el objeto como ajustado.
            6. devuelve self.'''

        if len(X_train)!=len(y_train):
            raise ValueError("X_train e y_train deben de medir lo mismo.")
        if all(len(x)!=30 for x in X_train):
            raise ValueError("El vector debe de tener 30 características.")
        
        self.Xtrain_estandarizados=self.scaler.fit_transform(X_train)
        self.reductor=self.reductor.fit(self.Xtrain_estandarizados, y_train)
        self.lista_clases_observadas_entrenamiento+[clase for clase in list(set(y_train)) if clase not in self.lista_clases_observadas_entrenamiento]
        
        self.is_fitted=True
        
        self.scaler_mean_=self.scaler.mean_
        self.scaler_scale_=self.scaler.scale_
        if self.method=="lda":
            aux=np.asarray([s[0] for s in self.reductor.scalings_])
            if aux.shape==(30,):
                self.projection_vector_=aux
        if self.method=="nca":
            aux=self.reductor.components_[0]
            if aux.shape==(30,):
                self.projection_vector_=aux
        return self

    def transform(self, X):
        '''El método:
            1. comprueba que el transformador está ajustado.
            2. aplica scaler.transform.
            3. aplica reductor.transform.
            4. devuelve un vector.'''
        if self.is_fitted==False:
            raise ValueError("La clase no está entrenada.")
        if not(X.shape[0]>0 and X.shape[1]==30):
            raise ValueError("La matriz no es de la forma (M, 30).")
        self.X_scaler=self.scaler.transform(X)
        self.X_reductor=self.reductor.transform(self.X_scaler)
        if len(self.X_reductor)!=len(X) or len(self.X_reductor[0])!=1:
            return None
        return self.X_reductor[:, 0]

    def fit_transform(self, X_train, y_train):
        return self.fit(X_train, y_train).transform(X_train)
############################################
############################################
def transform_feature_sequence_to_scalar(sequence, transformer):
    '''La función devuelve un objeto HAPTScalarSequence.'''
    observations = transformer.transform(sequence.features)
    if observations.shape[0] != sequence.features.shape[0]:
        raise ValueError("El número de observaciones no coincide con el número de ventanas.")
    return HAPTScalarSequence(experiment_id=sequence.experiment_id,
                              subject_id=sequence.subject_id,
                              split=sequence.split,
                              block_id=sequence.block_id,
                              observations=observations,
                              labels=sequence.labels,
                              original_labels=sequence.original_labels,
                              start_samples=sequence.start_samples,
                              end_samples=sequence.end_samples,
                             )
############################################
############################################
def fit_scalar_transformer(data, *, method="lda"):
    '''La función crea un HAPTScalarTransformer, lo ajusta con las características y etiquetas de entrenamiento y devuelve el transformador ajustado.'''
    transformador=HAPTScalarTransformer(method=method)
    lista_x_=np.vstack([secuencia.features for secuencia in data.train_sequences])
    lista_y_=np.concatenate([secuencia.labels for secuencia in data.train_sequences])
    transformador=transformador.fit(lista_x_, lista_y_)
    return transformador
############################################
############################################
def apply_scalar_transformer(data, transformer):
    '''Comprueba que el transformador está ajustado y lo aplica sin reajuste a todas las secuencias de entrenamiento y prueba por separado.'''
    if transformer.is_fitted==False:
        raise ValueError("El transformador no está ajustado.")
    lista_train_secuencias_scalar=[transform_feature_sequence_to_scalar(secuencia, transformer) for secuencia in data.train_sequences]
    lista_test_secuencias_scalar=[transform_feature_sequence_to_scalar(secuencia, transformer) for secuencia in data.test_sequences]
    return lista_train_secuencias_scalar, lista_test_secuencias_scalar
############################################
############################################
@dataclass
class HAPTScalarData:
    train_sequences: tuple
    test_sequences: tuple
    transformer: HAPTScalarTransformer
    method: str
    feature_names: tuple
    grouped_activity_id_to_name: dict
    window_size: int
    step_size: int
    sampling_frequency_hz: float
############################################
############################################
def transform_features_to_scalars(
    hapt_feature,
    *,
    method="lda",
    random_state=0,
    max_iter=200,
    tol=1e-5,
    nca_init="auto",
):
    '''La función ejecuta fit_scalar_transformer y apply_scalar_transformer sucesivamente y devuelve un objeto HAPTScalarData.'''
    
    trans=fit_scalar_transformer(data=hapt_feature, method=method)
    train_t, test_t,=apply_scalar_transformer(data=hapt_feature, transformer=trans)
    return HAPTScalarData(train_sequences=train_t,
                          test_sequences=test_t,
                          transformer=trans,
                          method=str(method),
                          feature_names=tuple(feature_names),
                          grouped_activity_id_to_name=dict(diccionario_actividades_agrupadas__id_nombre),
                          window_size=int(hapt_feature.window_size),
                          step_size=int(hapt_feature.step_size),
                          sampling_frequency_hz=float(hapt_feature.sampling_frequency_hz))
############################################
############################################
HAPTScalarData_lda=transform_features_to_scalars(hapt_feature=secuencia_feature, method="lda")
HAPTScalarData_nca=transform_features_to_scalars(hapt_feature=secuencia_feature, method="nca")
############################################
############################################
def save_scalar_data(data, output_path):
    with open(output_path, 'wb') as archivo:
        pickle.dump(data, archivo)
    return

def load_scalar_data(input_path):
    with open(input_path, 'rb') as f:
        datos=pickle.load(f)
    return datos
############################################
############################################
save_scalar_data(data=HAPTScalarData_lda, output_path='./transformacion_dataset/archivo_secuencias_scalar_lda.pkl')
save_scalar_data(data=HAPTScalarData_nca, output_path='./transformacion_dataset/archivo_secuencias_scalar_nca.pkl')
############################################
############################################
def print_feature_summary(data):
    print("----------------------------------------------------------")
    train_sequences=data.train_sequences
    print("TRAIN")
    print("El número de secuencias es:", len(train_sequences))
    print("El número total de observaciones es:", sum([len(s.observations) for s in train_sequences]))
    print("El número de sujetos presentes es:", len(list(set([s.subject_id for s in train_sequences]))))
    print("El número de experimentos presentes es:", len(list(set([s.experiment_id for s in train_sequences]))))
    print("----------------------------------------------------------")
    test_sequences=data.test_sequences
    print("TEST")
    print("El número de secuencias es:", len(test_sequences))
    print("El número total de observaciones es:", sum([len(s.observations) for s in test_sequences]))
    print("El número de sujetos presentes es:", len(list(set([s.subject_id for s in test_sequences]))))
    print("El número de experimentos presentes es:", len(list(set([s.experiment_id for s in test_sequences]))))
    print("----------------------------------------------------------")