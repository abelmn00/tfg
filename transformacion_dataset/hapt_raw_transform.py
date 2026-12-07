############################################
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import re
import json
############################################
############################################
diccionario_actividades__id_nombre = {
1: "WALKING",
2: "WALKING_UPSTAIRS",
3: "WALKING_DOWNSTAIRS",
4: "SITTING",
5: "STANDING",
6: "LAYING",
7: "STAND_TO_SIT",
8: "SIT_TO_STAND",
9: "SIT_TO_LIE",
10: "LIE_TO_SIT",
11: "STAND_TO_LIE",
12: "LIE_TO_STAND" }
############################################
############################################
def comprobador_carpetas(ruta_dataset):
    '''Comprueba que existen:
    · RawData/labels.txt
    · Train/subject_id_train.txt
    · Test/subject_id_test.txt
    Si falta alguno, lanza FileNotFoundError.
    '''
    ruta_principal = Path(ruta_dataset).expanduser().resolve()
    if ruta_principal.name == 'RawData':
        ruta_principal = ruta_principal.parent

    rutas_necesarias = [
        ruta_principal / 'RawData',
        ruta_principal / 'RawData' / 'labels.txt',
        ruta_principal / 'Train' / 'subject_id_train.txt',
        ruta_principal / 'Test' / 'subject_id_test.txt',
    ]
    faltan = [str(ruta) for ruta in rutas_necesarias if not ruta.exists()]
    if faltan:
        raise FileNotFoundError('Faltan los siguientes elementos:\n - ' + '\n - '.join(faltan))

    return ruta_principal
############################################
############################################
def carga_sujetos_conjuntos(ruta_dataset):
    '''Carga los ficheros y devuelve dos conjuntos de enteros: train_subjects, test_subjects.'''
    ruta_train_subjects = Path(ruta_dataset) / 'Train' / 'subject_id_train.txt'
    ruta_test_subjects = Path(ruta_dataset) / 'Test'/ 'subject_id_test.txt'
    train_subjects = set(np.atleast_1d(np.loadtxt(ruta_train_subjects, dtype=int)).tolist())
    test_subjects = set(np.atleast_1d(np.loadtxt(ruta_test_subjects, dtype=int)).tolist())

    interseccion=train_subjects & test_subjects
    if interseccion:
        raise ValueError('La intersección no es vacía. Es:', sorted(interseccion))
    return train_subjects, test_subjects
############################################
############################################
@dataclass
class FicherosPorExperimento:
    experimento_id: int
    usuario_id: int
    fichero_acc: str
    fichero_gyro: str

def descubridor_ficheros(ruta_dataset, lista_ids_usuarios_a_encontrar=None):
    '''La función:
        1. busca ficheros de la forma: acc_expXX_userYY.txt y extrae XX e YY.
        2. para cada fichero de acelerómetro, comprueba que existe el fichero de giróscopo correspondiente.
        3. devuelve una lista de elementos de la forma: (experiment_id, subject_id, acc_path, gyro_path).'''
    ruta_RawData = Path(ruta_dataset) / 'RawData'
    if not (ruta_RawData.exists()):
        raise FileNotFoundError("No existe RawData")

    usuarios = None if lista_ids_usuarios_a_encontrar is None else set(lista_ids_usuarios_a_encontrar)
    patron = re.compile(r'acc_exp(\d+)_user(\d+)\.txt$')
    lista_ruta_para_buscador=[]

    for ruta_acc in sorted(ruta_RawData.glob('acc_exp*_user*.txt')):
        coincidencia = patron.fullmatch(ruta_acc.name)
        if coincidencia is None:
            continue
        num_exp, num_usu = map(int, coincidencia.groups())
        if usuarios is not None and num_usu not in usuarios:
            continue

        nombre_gyro = f'gyro_exp{num_exp:02d}_user{num_usu:02d}.txt'
        ruta_gyro = ruta_RawData / nombre_gyro
        if not ruta_gyro.exists():
            raise FileNotFoundError(f'Falta el fichero {nombre_gyro}.')

        lista_ruta_para_buscador.append(FicherosPorExperimento(
            experimento_id=num_exp,
            usuario_id=num_usu,
            fichero_acc=ruta_acc.name,
            fichero_gyro=nombre_gyro,
        ))

    lista_ruta_para_buscador.sort(key=lambda f: (f.usuario_id, f.experimento_id))
    return lista_ruta_para_buscador
############################################
############################################
@dataclass
class Label:
    experimento_id: int
    usuario_id: int
    conjunto_de_bloques: list
############################################
############################################
def diccionario_a_label_class(diccionario__bloques_y_ventanas):
    lista_clases_label=[]

    for experimento_usuario in sorted(diccionario__bloques_y_ventanas):
        conjunto_bloques = diccionario__bloques_y_ventanas[experimento_usuario]
        lista_clases_label.append(Label(experimento_id=experimento_usuario[0], usuario_id=experimento_usuario[1], conjunto_de_bloques=conjunto_bloques))

    return lista_clases_label
############################################
############################################
def creador_lista_ventanas_e_intervalos(ruta_dataset, window_size):
    '''La función:
        1. carga labels.txt.
        2. comprueba que tiene cinco columnas.
        3. convierte cada fila (e,u,c,b,f) en (e, u, c, b−1, f): (e = id experimento, u = id sujeto, c = id actividad, b = primera muestra de actividad, f = ultima muestra de actividad).
        4. comprueba que c está en {1,...,12}.
        5. agrupa los intervalos en un diccionario cuya clave es (experiment_id, subject_id).
        6. comprueba que no hay solapamientos.'''
    ruta_RawData_labels = Path(ruta_dataset) / 'RawData' / 'labels.txt'
    cargo_de_labels = np.atleast_2d(np.loadtxt(ruta_RawData_labels, dtype=int))
    if cargo_de_labels.shape[1] != 5:
        raise ValueError(f'labels.txt tiene {cargo_de_labels.shape[1]} columnas y debe tener 5.')

    intervalos_por_experimento={}
    for i, fila in enumerate(cargo_de_labels):
        e, u, c, b, f = map(int, fila)
        if c not in diccionario_actividades__id_nombre.keys():
            raise ValueError('El valor c de la fila', i, 'es', c, 'que no está dentro de (1, ..., 12).')
        key_dicc=(e, u)
        b-=1
        item_dicc=[c, b, f]
        if b<0 or f<=b:
            raise
        intervalos_por_experimento.setdefault((e, u), []).append([c, b, f])

    diccionario__experiment_subject_id={}

    for experimento_usuario, intervalos_actividades in intervalos_por_experimento.items():
        intervalos_actividades.sort(key=lambda x: x[1])
        lista_bloques=[]
        lista_bloque=[]
        final_anterior=None
        for intervalo in intervalos_actividades:
            inicio, final = intervalo[1], intervalo[2]
            if final_anterior is not None and inicio < final_anterior:
                raise ValueError(f'Hay intervalos solapados para {key_dicc}.')
            if final_anterior is not None and inicio != final_anterior:
                lista_bloques.append(tuple(lista_bloque))
                lista_bloque=[]
            lista_bloque.append(intervalo)
            final_anterior=final
        if lista_bloque:
            lista_bloques.append(tuple(lista_bloque))
        diccionario__experiment_subject_id[experimento_usuario]=lista_bloques

    return diccionario_a_label_class(diccionario__experiment_subject_id)
############################################
############################################
@dataclass
class Ventana:
    experimento_id: int
    usuario_id: int
    bloque_id: int
    ventana_id: int
    actividad_id: int
    instante_inicio: int
    instante_final: int
    tamanno_ventana: int
    lista_valores_ventana: list
############################################
############################################
@dataclass
class Bloque:
    experimento_id: int
    usuario_id: int
    bloque_id: int
    numero_ventanas: int
    lista_de_ventanas: list
############################################
############################################
def load_six_channel_signal(exp_id, usu_id, fichero, ruta_dataset):
    '''La función:
        1. carga los ficheros como float64.
        2. comprueba que cada uno tiene tres columnas.
        3. comprueba que tienen el mismo número de filas.
        4. comprueba que no contienen NaN ni valores infinitos.
        5. los concatena por columnas.'''
    ruta=Path(ruta_dataset) / 'RawData'
    acc = np.atleast_2d(np.loadtxt(ruta / fichero.fichero_acc , dtype='float64'))
    gyro = np.atleast_2d(np.loadtxt(ruta / fichero.fichero_gyro , dtype='float64'))
    
    if acc.shape[1] != 3 or gyro.shape[1] != 3:
        raise ValueError('Los ficheros acc y gyro deben tener exactamente tres columnas.')
    if len(acc) != len(gyro):
        raise ValueError('acc y gyro no tienen el mismo número de filas.')
    if not np.isfinite(acc).all() or not np.isfinite(gyro).all():
        raise ValueError('acc o gyro contiene NaN o infinito.')

    return np.concatenate([acc, gyro], axis=1)
############################################
############################################
def creador_de_ventanas(clase_label_interval, num_bloque, fichero, ruta_dataset,
                        window_size=25, step_size=25, signal=None):
    '''Crea ventanas completas de longitud fija dentro de cada intervalo.'''
    conjunto_bloques=clase_label_interval.conjunto_de_bloques[num_bloque]
    lista_ventanas=[]
    if signal is None:
        signal=load_six_channel_signal(
            clase_label_interval.experimento_id,
            clase_label_interval.usuario_id,
            fichero,
            ruta_dataset,
        )

    for actividad, inicio, final in conjunto_bloques:
        if final > len(signal):
            raise ValueError('Un intervalo termina después de la última muestra de la señal.')
        for inicio_ventana in range(inicio, final-window_size+1, step_size):
            final_ventana=inicio_ventana+window_size
            lista_ventanas.append(Ventana(
                experimento_id=clase_label_interval.experimento_id,
                usuario_id=clase_label_interval.usuario_id,
                bloque_id=num_bloque+1,
                ventana_id=len(lista_ventanas)+1,
                actividad_id=actividad,
                instante_inicio=inicio_ventana,
                instante_final=final_ventana,
                tamanno_ventana=window_size,
                lista_valores_ventana=signal[inicio_ventana:final_ventana].copy(),
            ))
            
    return lista_ventanas
############################################
############################################
def creador_de_bloques(clase_label_interval, fichero, ruta_dataset,
                       window_size=25, step_size=25):
    '''Construye los bloques y sus ventanas.'''
    conjunto_bloques=clase_label_interval.conjunto_de_bloques
    lista_bloques=[]
    signal=load_six_channel_signal(
        clase_label_interval.experimento_id,
        clase_label_interval.usuario_id,
        fichero,
        ruta_dataset,
    )

    for num_bloque in range(len(conjunto_bloques)):
        ventanas=creador_de_ventanas(
            clase_label_interval, num_bloque, fichero, ruta_dataset,
            window_size=window_size, step_size=step_size, signal=signal,
        )
        lista_bloques.append(Bloque(
            experimento_id=clase_label_interval.experimento_id,
            usuario_id=clase_label_interval.usuario_id,
            bloque_id=num_bloque+1,
            numero_ventanas=len(ventanas),
            lista_de_ventanas=ventanas
        ))
    return lista_bloques
############################################
############################################
@dataclass
class HAPTSequence:
    experiment_id: int
    subject_id: int
    split: str
    block_id: int
    windows: np.ndarray
    labels: np.ndarray
    start_samples: np.ndarray
    end_samples: np.ndarray

    def __post_init__(self):
        if self.windows.ndim != 3 or self.windows.shape[2] != 6:
            raise ValueError('windows debe tener forma (n_windows, window_size, 6).')
        n=len(self.windows)
        if any(v.shape != (n,) for v in (self.labels, self.start_samples, self.end_samples)):
            raise ValueError('labels, start_samples y end_samples deben tener una entrada por ventana.')
        if np.any((self.labels < 1) | (self.labels > 12)):
            raise ValueError('Las etiquetas deben pertenecer a {1,...,12}.')

    @property
    def n_windows(self):
        return len(self.windows)

    def run_lengths(self):
        if self.n_windows == 0:
            return []
        cambios=np.flatnonzero(self.labels[1:] != self.labels[:-1])+1
        inicios=np.r_[0, cambios]
        finales=np.r_[cambios, self.n_windows]
        return [(int(self.labels[i]), int(f-i)) for i, f in zip(inicios, finales)]
############################################
############################################
@dataclass
class HAPTTransformedData:
    train_sequences: tuple
    test_sequences: tuple
    window_size: int
    step_size: int
    sampling_frequency_hz: float
    activity_id_to_name: dict

    def summary(self):
        def resumen(secuencias):
            etiquetas=np.concatenate([s.labels for s in secuencias]) if secuencias else np.array([], dtype=int)
            return {
                'n_sequences': len(secuencias),
                'n_windows': len(etiquetas),
                'subjects': sorted({s.subject_id for s in secuencias}),
                'experiments': sorted({s.experiment_id for s in secuencias}),
            }
        return {
            'window_size_samples': self.window_size,
            'step_size_samples': self.step_size,
            'sampling_frequency_hz': self.sampling_frequency_hz,
            'train': resumen(self.train_sequences),
            'test': resumen(self.test_sequences),
        }
############################################
############################################
def _bloque_a_secuencia(bloque, split):
    if bloque.numero_ventanas == 0:
        return None
    ventanas=bloque.lista_de_ventanas
    return HAPTSequence(
        experiment_id=bloque.experimento_id,
        subject_id=bloque.usuario_id,
        split=split,
        block_id=bloque.bloque_id,
        windows=np.stack([v.lista_valores_ventana for v in ventanas]),
        labels=np.asarray([v.actividad_id for v in ventanas], dtype=np.int64),
        start_samples=np.asarray([v.instante_inicio for v in ventanas], dtype=np.int64),
        end_samples=np.asarray([v.instante_final for v in ventanas], dtype=np.int64),
    )
############################################
############################################
def transform_hapt_raw(ruta_dataset, window_size, step_size=None, sampling_frequency_hz=50.0):
    '''La función:
        1. valida window_size, step_size y la frecuencia.
        2. localiza la raíz del conjunto.
        3. lee los sujetos de entrenamiento y prueba.
        4. lee los intervalos etiquetados.
        5. descubre los experimentos.
        6. para cada experimento:
            a. determina si su sujeto pertenece a entrenamiento o prueba.
            b. carga la señal de seis canales.
            c. obtiene sus intervalos.
            d. los divide en bloques.
            e. ventanea cada bloque.
            f. añade la secuencia resultante a la colección correspondiente.
        7. ordena las secuencias por sujeto, experimento y bloque.
        8. devuelve un objeto HAPTTransformedData.'''
    
    ruta_dataset=comprobador_carpetas(ruta_dataset)

    train_usuarios_ids, test_usuarios_ids = carga_sujetos_conjuntos(ruta_dataset)
    
    labels_txt=creador_lista_ventanas_e_intervalos(ruta_dataset, window_size)
    labels_txt_dict={(label.experimento_id, label.usuario_id): label for label in labels_txt}

    lista_ficheros=descubridor_ficheros(ruta_dataset)

    l_train=[]
    l_test=[]
    for fichero in lista_ficheros:
        if fichero.usuario_id in train_usuarios_ids:
            split='train'
        elif fichero.usuario_id in test_usuarios_ids:
            split='test'
        else:
            raise ValueError(f'El sujeto {fichero.usuario_id} no pertenece ni a train ni a test.')

        experimento_usuario=(fichero.experimento_id, fichero.usuario_id)
        if experimento_usuario not in labels_txt_dict:
            raise ValueError(f'No hay etiquetas para experimento/sujeto {experimento_usuario}.')

        bloques=creador_de_bloques(
            labels_txt_dict[experimento_usuario], fichero, ruta_dataset,
            window_size=window_size, step_size=step_size,
        )
        for bloque in bloques:
            secuencia=_bloque_a_secuencia(bloque, split)
            if secuencia is None:
                continue
            (l_train if split == 'train' else l_test).append(secuencia)

    l_train.sort(key=lambda s: (s.subject_id, s.experiment_id, s.block_id))
    l_test.sort(key=lambda s: (s.subject_id, s.experiment_id, s.block_id))
    return HAPTTransformedData(
        train_sequences=tuple(l_train),
        test_sequences=tuple(l_test),
        window_size=window_size,
        step_size=step_size,
        sampling_frequency_hz=float(sampling_frequency_hz),
        activity_id_to_name=dict(diccionario_actividades__id_nombre),
    )

############################################
############################################
def save_transformed_data(data, output_path):
    '''Guarda el resultado en un fichero .npz comprimido.'''
    output_path=Path(output_path).expanduser().resolve()
    if output_path.suffix.lower() != '.npz':
        output_path=output_path.with_suffix('.npz')
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def pack(secuencias):
        return np.asarray([{
            'experiment_id': s.experiment_id, 'subject_id': s.subject_id,
            'split': s.split, 'block_id': s.block_id, 'windows': s.windows,
            'labels': s.labels, 'start_samples': s.start_samples,
            'end_samples': s.end_samples,
        } for s in secuencias], dtype=object)

    np.savez_compressed(
        output_path, train_sequences=pack(data.train_sequences),
        test_sequences=pack(data.test_sequences), window_size=data.window_size,
        step_size=data.step_size, sampling_frequency_hz=data.sampling_frequency_hz,
        activity_id_to_name=np.asarray(data.activity_id_to_name, dtype=object),
    )
    return output_path
############################################
############################################
def load_transformed_data(input_path):
    '''Carga un fichero creado con save_transformed_data.'''
    with np.load(Path(input_path).expanduser().resolve(), allow_pickle=True) as stored:
        def unpack(nombre):
            resultado=[]
            for item in stored[nombre]:
                p=item.item() if hasattr(item, 'item') else item
                resultado.append(HAPTSequence(
                    int(p['experiment_id']), int(p['subject_id']), str(p['split']),
                    int(p['block_id']), np.asarray(p['windows'], dtype=float),
                    np.asarray(p['labels'], dtype=int),
                    np.asarray(p['start_samples'], dtype=int),
                    np.asarray(p['end_samples'], dtype=int),
                ))
            return tuple(resultado)
        return HAPTTransformedData(
            unpack('train_sequences'), unpack('test_sequences'),
            int(stored['window_size']), int(stored['step_size']),
            float(stored['sampling_frequency_hz']), stored['activity_id_to_name'].item(),
        )
############################################
############################################
def print_summary(data):
    print(json.dumps(data.summary(), indent=2, ensure_ascii=False))