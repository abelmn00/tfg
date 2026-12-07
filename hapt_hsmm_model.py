############################################
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Literal
import json
import pickle

import numpy as np
from scipy.integrate import quad
from scipy.stats import gamma as gamma_distribution
from scipy.stats import nbinom, poisson
from sklearn.metrics import (
accuracy_score,
balanced_accuracy_score,
classification_report,
confusion_matrix,
f1_score,
)
############################################
############################################
from transformacion_dataset.hapt_feature_transform import diccionario_actividades_agrupadas__id_nombre
from transformacion_dataset.hapt_scalar_transform import (
    diccionario_actividades_agrupadas__id_nombre,
    feature_names,
    HAPTScalarSequence,
    HAPTScalarData,
    HAPTScalarTransformer,
    load_scalar_data,
)
lda=load_scalar_data(input_path='transformacion_dataset/archivo_secuencias_scalar_lda.pkl')
nca=load_scalar_data(input_path='transformacion_dataset/archivo_secuencias_scalar_nca.pkl')
############################################
############################################
DurationModel = [
    "empirical",
    "poisson",
    "negative_binomial",
    "gamma",
]
############################################
############################################
N_STATES = 5
STATE_IDS = np.arange(N_STATES, dtype=np.int64)
############################################
############################################
class TrainedHAPTHSMM:
    def __init__(self, modelo_gaussian, familia_duracion, distribucion_inicial, diccionario_actividades_nombre):
        if not (type(modelo_gaussian) is GaussianHSMM):
            raise ValueError("modelo_gaussian debe ser de la clase GaussianHSMM")
        if not (familia_duracion in DurationModel):
            raise ValueError("familia_duracion debe estar en DurationModel")

        self.modelo_gaussian=modelo_gaussian
        self.familia_duracion=familia_duracion

        self.medias_gaussianas=modelo_gaussian.emissions.means
        self.escalas_gaussianas=modelo_gaussian.emissions.scales
        self.matriz_duraciones=modelo_gaussian.durations
        self.matriz_transiciones=modelo_gaussian.tmat

        self.distribucion_inicial=distribucion_inicial

        self.nombres_estados=diccionario_actividades_nombre

    def summary(self):
        '''Produce un diccionario serializable.'''
        return asdict(self)
############################################
############################################
conjunto_etiquetas={0,1,2,3,4}

class DecodedHAPTSequence:
    def __init__(self, experimento, sujeto, bloque, observaciones_escalares, etiquetas_verdaderas, etiquetas_reconstruidas_Viterbi, etiquetas_HAPT_originales, posiciones_iniciales_ventanas, posiciones_finales_ventanas):
        if not (all(num in conjunto_etiquetas for num in etiquetas_reconstruidas_Viterbi)):
            raise ValueError("El atributo etiquetas_reconstruidas_Viterbi:", etiquetas_reconstruidas_Viterbi, "\n tiene algún valor que no está en: ", conjunto_etiquetas)
        self.experimento=experimento
        self.sujeto=sujeto
        self.bloque=bloque
        self.observaciones_escalares=observaciones_escalares
        self.etiquetas_verdaderas=etiquetas_verdaderas
        self.etiquetas_reconstruidas_Viterbi=etiquetas_reconstruidas_Viterbi
        self.etiquetas_HAPT_originales=etiquetas_HAPT_originales
        self.posiciones_iniciales_ventanas=posiciones_iniciales_ventanas
        self.posiciones_finales_ventanas=posiciones_finales_ventanas

    def accuracy(self):
        N=len(self.etiquetas_verdaderas)
        acc=0
        for s, ss in self.etiquetas_verdaderas, self.etiquetas_reconstruidas_Viterbi:
            if s==ss:
                acc+=1
        return (1/N)*acc
############################################
############################################
class HAPTViterbiResult:
    def __init__(self, secuencias_decodificadas, metricas_agregadas, diccionario_actividades_nombre):
        self.secuencias_decodificadas=secuencias_decodificadas
        self.metricas=metricas_agregadas
        self.diccionario_nombres_estados=diccionario_actividades_nombre

    def summary(self):
        ''' Indica el número de secuencias, el número total de observaciones y las métricas.'''
        print("El número de secuencias es:", len(self.secuencias_decodificadas))
        print("El número total de observaciones es:", len(self.secuencias_decodificadas))
        print("Las métricas de la secuencias son:", len(self.metricas))
        return
############################################
############################################
def _require_hsmmlearn():
    '''Comprueba que se pueda importar la clase GaussianHSMM.'''
    try:
        from hsmmlearn.hsmm import GaussianHSMM
    except:
        raise ImportError("No se ha podido importar GaussianHSMM") 
############################################
############################################
def _validate_scalar_data(etiquetas_entrenamiento, secuencias_entrenamiento=None, secuencias_prueba=None):
    '''Comprueba:
        1. que existen secuencias de entrenamiento.
        2. que existen secuencias de prueba.'''
    if secuencias_entrenamiento==None:
        raise ValueError("No existen secuencias de entrenamiento")
    if secuencias_prueba==None:
        raise ValueError("No existen secuencias de prueba")
    return True
############################################
############################################
def _extract_runs(labels):
    '''Recibe una secuencia unidimensional no vacía y devuelve dos arrays:
        · estados de cada segmento maximal.
        · duraciones de cada segmento.'''
    lista_estados, lista_duraciones=[],[]
    if len(labels) == 0:
        raise ValueError("labels no debe ser una lista vacía.")
    estado_actual = labels[0]
    contador = 1
    for i in range(1, len(labels)):
        if labels[i] == estado_actual:
            contador += 1
        else:
            lista_estados.append(int(estado_actual))
            lista_duraciones.append(contador)
            estado_actual = labels[i]
            contador = 1
    lista_estados.append(int(estado_actual))
    lista_duraciones.append(contador)
    if len(lista_estados)==len(lista_duraciones):
        return lista_estados, lista_duraciones
############################################
############################################
def estimate_start_probability(lista_train_sequences, alpha=1):
    '''Estima la probabilidad inicial de cada estado con el primer estado de cada secuencia de entrenamiento.'''
    primer_estado_por_ventana_bloque=[]
    for secuencia in lista_train_sequences:
        primer_estado_por_ventana_bloque.append(secuencia.labels[0])

    numero_bloques=len(primer_estado_por_ventana_bloque)

    c_i=[primer_estado_por_ventana_bloque.count(i) for i in range(N_STATES)]

    vector=[(c_i_i+alpha)/(numero_bloques + 5*alpha) for c_i_i in c_i]
    if (sum(vector)>1 or sum(vector)<0.99) or any(pi<0 for pi in vector):
        print("El vector es:", vector)
        print("La suma del vector es:", sum(vector))
        raise ValueError("Ha ocurrido un error al crear el vector")
    else:
        return vector
############################################
############################################
def estimate_transition_matrix(lista_train_sequences, alpha=1):
    '''Estima la matriz de transición.'''
    diccionario_transiciones=dict(sorted([((i,j),0) for i in range(N_STATES) for j in range(N_STATES)]))
    for secuencia in lista_train_sequences:
        estados, duraciones= _extract_runs(secuencia.labels)    
        for i_estado in range(len(estados)-1):
            estado_i=estados[i_estado]
            estado_i_=estados[i_estado+1]
            diccionario_transiciones[(estado_i,estado_i_)]+=1
    diccionario_transiciones[(0,0)]=0
    diccionario_transiciones[(1,1)]=0
    diccionario_transiciones[(2,2)]=0
    diccionario_transiciones[(3,3)]=0
    diccionario_transiciones[(4,4)]=0

    matriz_transicion=[[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0]]
    for (i,j) in diccionario_transiciones.keys():
        if i!=j:
            n_ij=diccionario_transiciones[(i,j)]
            suma_fila_i_=sum([diccionario_transiciones[(i,k)]+alpha for k in range(N_STATES) if k!=i])
            a_ij=(n_ij+alpha)/(suma_fila_i_)
            matriz_transicion[i][j]=a_ij

    if len(matriz_transicion)!=5 or any(sum(fila)>1 or sum(fila)<0.99 for fila in matriz_transicion):
        print("La matriz de transición es:", matriz_transicion)
        print("El número de filas es:", len(matriz_transicion))
        raise ValueError("Ha ocurrido un error al crear la matriz de transición")
    return matriz_transicion
############################################
############################################
def estimate_gaussian_emissions(lista_train_sequences):
    '''Estima las emisiones gaussianas.'''
    lista_observaciones_0, lista_observaciones_1, lista_observaciones_2, lista_observaciones_3, lista_observaciones_4=[], [], [], [], []

    for secuencia in lista_train_sequences:
        observaciones_entrenamiento, labels_entrenamiento=secuencia.observations, secuencia.labels

        for i in range(len(labels_entrenamiento)):
            if labels_entrenamiento[i]==0:
                lista_observaciones_0.append(observaciones_entrenamiento[i])
            if labels_entrenamiento[i]==1:
                lista_observaciones_1.append(observaciones_entrenamiento[i])
            if labels_entrenamiento[i]==2:
                lista_observaciones_2.append(observaciones_entrenamiento[i])
            if labels_entrenamiento[i]==3:
                lista_observaciones_3.append(observaciones_entrenamiento[i])
            if labels_entrenamiento[i]==4:
                lista_observaciones_4.append(observaciones_entrenamiento[i])
    
    if lista_observaciones_0==[] or lista_observaciones_1==[] or lista_observaciones_2==[] or lista_observaciones_3==[] or lista_observaciones_4==[]:
        raise ValueError("No están todas las clases en el entrenamiento")

    N_0=len(lista_observaciones_0)
    N_1=len(lista_observaciones_1)
    N_2=len(lista_observaciones_2)
    N_3=len(lista_observaciones_3)
    N_4=len(lista_observaciones_4)

    media_0=sum(lista_observaciones_0)/N_0
    media_1=sum(lista_observaciones_1)/N_1
    media_2=sum(lista_observaciones_2)/N_2
    media_3=sum(lista_observaciones_3)/N_3
    media_4=sum(lista_observaciones_4)/N_4

    desv_tipica_min=10e-3

    desv_tipica_0_=(sum([(x_r - media_0)**2 for x_r in lista_observaciones_0])/N_0)**(1/2)
    desv_tipica_1_=(sum([(x_r - media_1)**2 for x_r in lista_observaciones_1])/N_1)**(1/2)
    desv_tipica_2_=(sum([(x_r - media_2)**2 for x_r in lista_observaciones_2])/N_2)**(1/2)
    desv_tipica_3_=(sum([(x_r - media_3)**2 for x_r in lista_observaciones_3])/N_3)**(1/2)
    desv_tipica_4_=(sum([(x_r - media_4)**2 for x_r in lista_observaciones_4])/N_4)**(1/2)

    desv_tipica_0=max(desv_tipica_min, desv_tipica_0_)
    desv_tipica_1=max(desv_tipica_min, desv_tipica_1_)
    desv_tipica_2=max(desv_tipica_min, desv_tipica_2_)
    desv_tipica_3=max(desv_tipica_min, desv_tipica_3_)
    desv_tipica_4=max(desv_tipica_min, desv_tipica_4_)
    
    return [float(media_0), float(media_1), float(media_2), float(media_3), float(media_4)], [float(desv_tipica_0), float(desv_tipica_1), float(desv_tipica_2), float(desv_tipica_3), float(desv_tipica_4)]
############################################
############################################
def collect_durations_by_state(lista_train_sequences):
    '''Crea un diccionario de duraciones con las duraciones de cada estado.'''
    diccionario_duraciones={0:[],1:[],2:[],3:[],4:[]}
    for secuencia in lista_train_sequences:
        estados, duraciones= _extract_runs(secuencia.labels)    
        for i in range(len(estados)):
            diccionario_duraciones[estados[i]].append(duraciones[i])

    if diccionario_duraciones[0]==[] or diccionario_duraciones[1]==[] or diccionario_duraciones[2]==[] or diccionario_duraciones[3]==[] or diccionario_duraciones[4]==[]:
        raise ValueError("No están todas las clases en el entrenamiento")

    return diccionario_duraciones
############################################
############################################
def choose_d_max(diccionario_estados_duraciones, quantil_global):
    '''Calcula d_max.'''
    if quantil_global == None:
        raise ValueError("quantil_global no tiene valor")
    D=sorted([di for Di in diccionario_estados_duraciones.values() for di in Di])
    d_max_=int(np.quantile(D, quantil_global))+1
    d_max=max(2, d_max_)
    return d_max
############################################
############################################
def _normalize_probabilities(lista__diccionario_estado__duracion_probabilidad):
    '''Normaliza las probabilidades que se le pasan.'''
    vector=[]
    for d_estado in lista__diccionario_estado__duracion_probabilidad:
        l=[]
        for (d,p) in d_estado.items():
            l.append(p)
        vector.append(l)
    if any(vi<0 for v in vector for vi in v):
        raise ValueError("El vector contiene algún elemento negativo")
    if any(float(vi)==float('inf') for v in vector for vi in v):
        raise ValueError("El vector contiene algún elemento infinito")
    if len(vector)!=N_STATES:
        raise ValueError("El vector no contiene", N_STATES, "filas para los", N_STATES, "estados")
    return vector
############################################
############################################
def _empirical_duration_probabilities(diccionario_estados_lista_duraciones, beta=1, quantile_dmax=None):
    '''Distribución empírica.'''
    d_max=choose_d_max(diccionario_estados_lista_duraciones, quantile_dmax)
    
    dicc0, dicc1, dicc2, dicc3, dicc4={}, {}, {}, {}, {}
    for duracion in range(1, d_max+1):
        n0_d=diccionario_estados_lista_duraciones[0].count(duracion)
        p0_d=(n0_d+beta)/(sum([diccionario_estados_lista_duraciones[0].count(n0_r) + beta for n0_r in range(1, d_max+1)]))
        
        n1_d=diccionario_estados_lista_duraciones[1].count(duracion)
        p1_d=(n1_d+beta)/(sum([diccionario_estados_lista_duraciones[1].count(n1_r) + beta for n1_r in range(1, d_max+1)]))

        n2_d=diccionario_estados_lista_duraciones[2].count(duracion)
        p2_d=(n2_d+beta)/(sum([diccionario_estados_lista_duraciones[2].count(n2_r) + beta for n2_r in range(1, d_max+1)]))

        n3_d=diccionario_estados_lista_duraciones[3].count(duracion)
        p3_d=(n3_d+beta)/(sum([diccionario_estados_lista_duraciones[3].count(n3_r) + beta for n3_r in range(1, d_max+1)]))

        n4_d=diccionario_estados_lista_duraciones[4].count(duracion)
        p4_d=(n4_d+beta)/(sum([diccionario_estados_lista_duraciones[4].count(n4_r) + beta for n4_r in range(1, d_max+1)]))
        
        if duracion<=d_max:
            dicc0[duracion]=p0_d
            dicc1[duracion]=p1_d
            dicc2[duracion]=p2_d
            dicc3[duracion]=p3_d
            dicc4[duracion]=p4_d
        else:
            dicc0[d_max]+=p0_d
            dicc1[d_max]+=p1_d
            dicc2[d_max]+=p2_d
            dicc3[d_max]+=p3_d
            dicc4[d_max]+=p0_d

    return [dicc0, dicc1, dicc2, dicc3, dicc4]
############################################
############################################
def _poisson_duration_probabilities(diccionario_estados_lista_duraciones, quantile_dmax=None):
    '''Distribución poisson.'''
    d_max=choose_d_max(diccionario_estados_lista_duraciones, quantile_dmax)
    dicc=[dict([(d,0) for d in range(1, d_max+1)]) for i in range(N_STATES)]
    dicc_n=[{}, {}, {}, {}, {}]
    
    for i in range(N_STATES):
        duraciones_estado=diccionario_estados_lista_duraciones[i]
        n=len(duraciones_estado)
        
        for duracion in duraciones_estado:
            lambda_=np.mean(np.asarray(duraciones_estado)- 1)
            probabilidad=poisson.pmf(duracion-1, mu=lambda_)
            if duracion<=d_max:
                dicc[i][duracion]+=probabilidad
            else:
                dicc[i][d_max]+=probabilidad
        
        suma=sum([p for (d,p) in dicc[i].items()])
        if suma!=0:
            for d in dicc[i]:
                p=dicc[i][d]
                dicc_n[i][d]=float(p/suma)

    return dicc_n
############################################
############################################
def _negative_binomial_duration_probabilities(diccionario_estados_lista_duraciones, quantile_dmax=None):
    '''Distribución negativa binomial.'''

    d_max=choose_d_max(diccionario_estados_lista_duraciones, quantile_dmax)
    dicc=[dict([(d,0) for d in range(1, d_max+1)]) for i in range(N_STATES)]
    dicc_n=[{}, {}, {}, {}, {}]

    for i in range(N_STATES):
        duraciones_estado=diccionario_estados_lista_duraciones[i]
        n=len(duraciones_estado)
        m=np.mean(duraciones_estado)-1
        v=np.var(duraciones_estado)

        for duracion in duraciones_estado:
            if m<=10e-5:
                dicc[i][1]=1.0
            else:
                if v>m:
                    p=m/v
                    r=(m**2)/(v-m)
                    probabilidad=nbinom.pmf(duracion-1, r, p)
                    if duracion<=d_max:
                        dicc[i][duracion]+=probabilidad
                    else:
                        dicc[i][d_max]+=probabilidad
                else:
                    pass
                    dicc_nuevo=_poisson_duration_probabilities(diccionario_estados_lista_duraciones=diccionario_estados_lista_duraciones, quantile_dmax=quantile_dmax)
                    dicc[i]=dicc_nuevo[i]

        suma=sum([p for (d,p) in dicc[i].items()])
        if suma!=0:
            for d in dicc[i]:
                p=dicc[i][d]
                dicc_n[i][d]=float(p/suma)
            
    return dicc_n
############################################
############################################
def _gamma_duration_probabilities(diccionario_estados_lista_duraciones, quantile_dmax=None):
    '''Distribución gamma.'''

    d_max=choose_d_max(diccionario_estados_lista_duraciones, quantile_dmax)
    cola=int(d_max-(1/2))

    dicc=[dict([(d,0) for d in range(1, cola+1)]) for i in range(N_STATES)]
    dicc_n=[{}, {}, {}, {}, {}]

    for i in range(N_STATES):
        duraciones_estado=diccionario_estados_lista_duraciones[i]
        n=len(duraciones_estado)
        m=np.mean(duraciones_estado)
        v=np.var(duraciones_estado)

        for duracion in duraciones_estado:
            if v<=10e-5:
                dicc[i][cola]=1.0
            else:
                k = (m**2)/v
                tetha= v/m
                integral_Y=gamma_distribution.cdf(duracion, a=k, scale=tetha, loc=0)
                if duracion<=cola:
                    dicc[i][duracion]+=integral_Y
                else:
                    dicc[i][cola]+=integral_Y
        dicc[i]=dict(sorted(dicc[i].items()))
        
        suma=sum([p for (d,p) in dicc[i].items()])
        if suma!=0:
            for d in dicc[i]:
                p=dicc[i][d]
                dicc_n[i][d]=float(p/suma)
    return dicc_n
############################################
############################################
def estimate_duration_matrix(data, nombre_distribucion, empirical_smoothing, quantile_dmax):
    '''Estima la distribución de duración con el nombre igual a nombre_distribucion.'''
    if not (nombre_distribucion in DurationModel):
        raise ValueError("nombre_distribucion no está en DurationModel")
    d=collect_durations_by_state(data.train_sequences)
    if nombre_distribucion == "empirical":
        probabilidades_duracion=_empirical_duration_probabilities(diccionario_estados_lista_duraciones=d, beta=empirical_smoothing, quantile_dmax=quantile_dmax)
    if nombre_distribucion == "poisson":
        probabilidades_duracion=_poisson_duration_probabilities(diccionario_estados_lista_duraciones=d, quantile_dmax=quantile_dmax)
    if nombre_distribucion == "negative_binomial":
        probabilidades_duracion=_negative_binomial_duration_probabilities(diccionario_estados_lista_duraciones=d, quantile_dmax=quantile_dmax)
    if nombre_distribucion == "gamma":
        probabilidades_duracion=_gamma_duration_probabilities(diccionario_estados_lista_duraciones=d, quantile_dmax=quantile_dmax)
    probabilidades_duracion=_normalize_probabilities(probabilidades_duracion)
    return probabilidades_duracion
############################################
############################################
def train_hapt_hsmm(
    data,
    *,
    duration_model="empirical",
    d_max=None,
    d_max_quantile=0.99,
    start_smoothing=1.0,
    transition_smoothing=1.0,
    empirical_duration_smoothing=1.0,
    minimum_emission_scale=1e-3,
):
    '''La función:
        1. comprueba hsmmlearn.
        2. valida la entrada.
        3. estima emisiones gaussianas.
        4. estima la distribución inicial.
        5. estima la matriz de transiciones.
        6. estima las duraciones.
        7. construye el modelo GaussianHSMM.
        8. construye el objeto TrainedHAPTHSMM.'''
    _require_hsmmlearn()
    if _validate_scalar_data([sec.labels for sec in data.train_sequences], data.train_sequences, data.test_sequences):
        medias__emisiones_gaussianas, desv_tipica__emisiones_gaussianas=estimate_gaussian_emissions(data.train_sequences)
        probabilidades_iniciales=estimate_start_probability(data.train_sequences, alpha=start_smoothing)
        matriz_transicion=estimate_transition_matrix(data.train_sequences, alpha=transition_smoothing)
        probabilidades_duraciones=estimate_duration_matrix(data=data, nombre_distribucion=duration_model, empirical_smoothing=empirical_duration_smoothing, quantile_dmax=d_max_quantile)

        medias__emisiones_gaussianas=np.array(medias__emisiones_gaussianas)
        desv_tipica__emisiones_gaussianas=np.array(desv_tipica__emisiones_gaussianas)
        probabilidades_duraciones=np.array(probabilidades_duraciones)
        matriz_transicion=np.array(matriz_transicion)
        probabilidades_iniciales=np.array(probabilidades_iniciales)

        modelo_gaussiano=GaussianHSMM(means=medias__emisiones_gaussianas, scales=desv_tipica__emisiones_gaussianas, durations=probabilidades_duraciones,tmat=matriz_transicion, startprob=probabilidades_iniciales)
        hsmm_entrenado=TrainedHAPTHSMM(modelo_gaussian=modelo_gaussiano, familia_duracion=duration_model, distribucion_inicial=probabilidades_iniciales, diccionario_actividades_nombre=diccionario_actividades_agrupadas__id_nombre)
        return hsmm_entrenado
    return None
############################################
############################################
def decode_sequence(trained, sequencia_data=None):
    '''Ejecuta Viterbi sobre una única secuencia escalar no vacía y devuelve una DecodedHAPTSequence.'''
    if sequencia_data==None:
        raise ValueError("No hay secuencia de escalares que decodificar.")
    labels_viterbi=trained.modelo_gaussian.decode(sequencia_data.observations)
    if labels_viterbi.shape!=sequencia_data.labels.shape:
        raise ValueError("No tienen la misma forma las labels viterbi que las etiquetas de las observaciones.")
    return DecodedHAPTSequence(experimento=sequencia_data.experiment_id,sujeto=sequencia_data.subject_id, bloque=sequencia_data.block_id, observaciones_escalares=sequencia_data.observations, etiquetas_verdaderas=sequencia_data.labels, etiquetas_reconstruidas_Viterbi=labels_viterbi, etiquetas_HAPT_originales=sequencia_data.original_labels, posiciones_iniciales_ventanas=sequencia_data.start_samples, posiciones_finales_ventanas=sequencia_data.end_samples)
############################################
############################################
def decode_test_sequences(trained, data):
    '''Evaluación test.'''
    return [decode_sequence(trained=trained, sequencia_data=secuencia) for secuencia in data.test_sequences]

def decode_train_sequences(trained, data):
    '''Evaluación train.'''
    return [decode_sequence(trained=trained, sequencia_data=secuencia) for secuencia in data.train_sequences]
############################################
############################################
def evaluate_decoded_sequences(decode_sequence):
    '''Calcula las métricas y devuelve un diccionario serializable.'''
    etiquetas_verdaderas=decode_sequence.etiquetas_verdaderas
    etiquetas_Viterbi=decode_sequence.etiquetas_reconstruidas_Viterbi
    nombres_labels=[0,1,2,3,4]

    acc=accuracy_score(etiquetas_verdaderas, etiquetas_Viterbi)

    bacc=balanced_accuracy_score(etiquetas_verdaderas, etiquetas_Viterbi)

    c_rep=classification_report(etiquetas_verdaderas, etiquetas_Viterbi)

    f1_macro=f1_score(etiquetas_verdaderas, etiquetas_Viterbi, average='macro')
    f1_weighted=f1_score(etiquetas_verdaderas, etiquetas_Viterbi, average='weighted')

    m_confusion=confusion_matrix(etiquetas_verdaderas, etiquetas_Viterbi, labels=nombres_labels)

    dicc_metricas_evaluacion={'accuracy':acc, 'balanced_accuracy':bacc, 'classification_report':c_rep, 'f1_macro':f1_macro, 'f1_weighted':f1_weighted, 'confusion_matrix':m_confusion}
    return dicc_metricas_evaluacion
############################################
############################################
def save_trained_hsmm(trained_hsmm, output_path):
    with open(output_path, "wb") as archivo:
        pickle.dump(trained_hsmm, archivo)
    return

def load_trained_hsmm(input_path):
    with open(input_path, 'rb') as archivo:
        pickle_loadeado=pickle.load(archivo)
    return pickle_loadeado

def save_viterbi_result(viterbi_result, output_path):
    with open(output_path, "wb") as archivo:
        pickle.dump(viterbi_result, archivo)
    return

def load_viterbi_result(input_path):
    with open(input_path, 'rb') as archivo:
        pickle_loadeado=pickle.load(archivo)
    return pickle_loadeado
############################################
############################################
def compare_duration_models(
    data,
    *,
    nombre_dataset,
    duration_models=(
    "empirical",
    "poisson",
    "negative_binomial",
    "gamma",
    ),
    d_max=None,
    d_max_quantile=0.99,
    ):
    '''Crea los modelos con train_hapt_hsmm para cada nombre de la familia en DurationModel, los guarda y crea las secuencias de Viterbi para sacar las métricas.'''
    dicc=dict([(d_familia,dict()) for d_familia in duration_models])
    lista_resultados_viterbi=[]

    print("empirical!")
    trained__empirical=train_hapt_hsmm(data, duration_model="empirical", d_max=d_max, d_max_quantile=d_max_quantile)
    ruta="trained__empirical__"+nombre_dataset+".pkl"
    save_trained_hsmm(trained_hsmm=trained__empirical, output_path=ruta)
    secuencias_decodificadas__empirical=decode_test_sequences(trained=trained__empirical, data=data)
    metricas__empirical=[evaluate_decoded_sequences(sec) for sec in secuencias_decodificadas__empirical]
    dicc['empirical']=metricas__empirical
    resultado_viterbi__empirical=HAPTViterbiResult(secuencias_decodificadas=secuencias_decodificadas__empirical, metricas_agregadas=metricas__empirical, diccionario_actividades_nombre=diccionario_actividades_agrupadas__id_nombre)
    lista_resultados_viterbi.append(resultado_viterbi__empirical)
    ruta="viterbi_result__empirical__"+nombre_dataset+".pkl"
    save_viterbi_result(viterbi_result=resultado_viterbi__empirical, output_path=ruta)

    print("poisson!")
    trained__poisson=train_hapt_hsmm(data, duration_model="poisson", d_max=d_max, d_max_quantile=d_max_quantile)
    ruta="trained__poisson__"+nombre_dataset+".pkl"
    save_trained_hsmm(trained_hsmm=trained__poisson, output_path=ruta)
    secuencias_decodificadas__poisson=decode_test_sequences(trained=trained__poisson, data=data)
    metricas__poisson=[evaluate_decoded_sequences(sec) for sec in secuencias_decodificadas__poisson]
    dicc['poisson']=metricas__poisson
    resultado_viterbi__poisson=HAPTViterbiResult(secuencias_decodificadas=secuencias_decodificadas__poisson, metricas_agregadas=metricas__poisson, diccionario_actividades_nombre=diccionario_actividades_agrupadas__id_nombre)
    lista_resultados_viterbi.append(resultado_viterbi__poisson)
    ruta="viterbi_result__poisson__"+nombre_dataset+".pkl"
    save_viterbi_result(viterbi_result=resultado_viterbi__poisson, output_path=ruta)
    
    print("negative_binomial!")
    trained__negative_binomial=train_hapt_hsmm(data, duration_model="negative_binomial", d_max=d_max, d_max_quantile=d_max_quantile)
    ruta="trained__negative_binomial__"+nombre_dataset+".pkl"
    save_trained_hsmm(trained_hsmm=trained__negative_binomial, output_path=ruta)
    secuencias_decodificadas__negative_binomial=decode_test_sequences(trained=trained__negative_binomial, data=data)
    metricas__negative_binomial=[evaluate_decoded_sequences(sec) for sec in secuencias_decodificadas__negative_binomial]
    dicc['negative_binomial']=metricas__negative_binomial
    resultado_viterbi__negative_binomial=HAPTViterbiResult(secuencias_decodificadas=secuencias_decodificadas__negative_binomial, metricas_agregadas=metricas__negative_binomial, diccionario_actividades_nombre=diccionario_actividades_agrupadas__id_nombre)
    lista_resultados_viterbi.append(resultado_viterbi__negative_binomial)
    ruta="viterbi_result__negative_binomial__"+nombre_dataset+".pkl"
    save_viterbi_result(viterbi_result=resultado_viterbi__negative_binomial, output_path=ruta)

    print("gamma!")
    trained__gamma=train_hapt_hsmm(data, duration_model="gamma", d_max=d_max, d_max_quantile=d_max_quantile)
    ruta="trained__gamma__"+nombre_dataset+".pkl"
    save_trained_hsmm(trained_hsmm=trained__gamma, output_path=ruta)
    secuencias_decodificadas__gamma=decode_test_sequences(trained=trained__gamma, data=data)
    metricas__gamma=[evaluate_decoded_sequences(sec) for sec in secuencias_decodificadas__gamma]
    dicc['gamma']=metricas__gamma
    resultado_viterbi__gamma=HAPTViterbiResult(secuencias_decodificadas=secuencias_decodificadas__gamma, metricas_agregadas=metricas__gamma, diccionario_actividades_nombre=diccionario_actividades_agrupadas__id_nombre)
    lista_resultados_viterbi.append(resultado_viterbi__gamma)
    ruta="viterbi_result__gamma__"+nombre_dataset+".pkl"
    save_viterbi_result(viterbi_result=resultado_viterbi__gamma, output_path=ruta)

    print("hecho!")
    return dicc, lista_resultados_viterbi
############################################
############################################
dicc_comparacion_lda, lista_viterbi_comparacion_lda=compare_duration_models(data=lda, nombre_dataset="lda")
dicc_comparacion_nca, lista_viterbi_comparacion_nca=compare_duration_models(data=nca, nombre_dataset="nca")
############################################
############################################
def print_model_summary(modelo_hsmm):
    print("El modelo es:", modelo_hsmm.modelo_gaussian)
    print("El modelo de duración es:", modelo_hsmm.familia_duracion)
    print("Las medias de las emisiones gaussianas son:", modelo_hsmm.medias_gaussianas)
    print("Las escalas de las emisiones gaussianas son:", modelo_hsmm.escalas_gaussianas)
    print("La matriz de duraciones es:", modelo_hsmm.matriz_duraciones)
    print("La matriz de transiciones es:", modelo_hsmm.matriz_transiciones)
    print("La distribución inicial es:", modelo_hsmm.distribucion_inicial)
    print("El diccionario estado:nombre_actividad es:", modelo_hsmm.nombres_estados)
    return
    
def print_viterbi_summary(viterbi_result):
    print("Las secuencias decodificadas son:", viterbi_result.secuencias_decodificadas)
    print("Las métricas resultantes son:", viterbi_result.metricas)
    print("El diccionario estado:nombre_actividad es:", viterbi_result.diccionario_nombres_estados)
    return