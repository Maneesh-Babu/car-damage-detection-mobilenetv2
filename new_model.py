from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

def create_model():
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Заморозим базовую модель
    base_model.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    
    # Два выхода для разных задач классификации
    damage_output = Dense(2, activation='softmax', name='damage_output')(x)
    cleanliness_output = Dense(2, activation='softmax', name='cleanliness_output')(x)
    
    model = Model(inputs=base_model.input, 
                 outputs=[damage_output, cleanliness_output])
    
    return model

# Создаем генераторы данных для обучения и валидации
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

# Путь к датасетам
TRAIN_DIR = 'car_data/training'
VAL_DIR = 'car_data/validation'

# Загружаем данные
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

# Создаем и компилируем модель
model = create_model()
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss={'damage_output': 'categorical_crossentropy',
          'cleanliness_output': 'categorical_crossentropy'},
    metrics=['accuracy']
)

# Обучаем модель
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=20,
    steps_per_epoch=len(train_generator),
    validation_steps=len(val_generator)
)

# Сохраняем модель
model.save('model.h5')