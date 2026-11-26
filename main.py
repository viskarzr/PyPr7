import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
from PIL import Image


class ImageClassifier:
    def __init__(self, train_dir, test_dir, img_size=(224, 224), batch_size=32):
        self.train_dir = train_dir
        self.test_dir = test_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.model = None
        self.class_names = []

    def prepare_data(self):
        train_datagen = ImageDataGenerator(
            rescale=1. / 255,
            validation_split=0.2,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            shear_range=0.2
        )

        test_datagen = ImageDataGenerator(rescale=1. / 255)

        self.train_generator = train_datagen.flow_from_directory(
            self.train_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )

        self.validation_generator = train_datagen.flow_from_directory(
            self.train_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=True
        )

        self.test_files = [f for f in os.listdir(self.test_dir)
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

        self.class_names = list(self.train_generator.class_indices.keys())
        print(f"Найдены классы: {self.class_names}")

    def build_model(self):
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=(self.img_size[0], self.img_size[1], 3)
        )

        base_model.trainable = False

        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.5)(x)
        predictions = Dense(len(self.class_names), activation='softmax')(x)

        self.model = Model(inputs=base_model.input, outputs=predictions)

        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        print("Модель создана успешно!")
        self.model.summary()

    def train(self, epochs=10):
        if self.model is None:
            self.build_model()

        print("Начинаем обучение...")

        history = self.model.fit(
            self.train_generator,
            epochs=epochs,
            validation_data=self.validation_generator,
            verbose=1
        )

        self.model.save('image_classifier_model.h5')
        print("Модель сохранена как 'image_classifier_model.h5'")

        return history

    def predict_single_image(self, image_path):
        if self.model is None:
            try:
                self.model = keras.models.load_model('image_classifier_model.h5')
            except:
                print("Модель не найдена! Сначала обучите модель.")
                return None, None

        try:
            img = Image.open(image_path).convert('RGB')
            img = img.resize(self.img_size)
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            predictions = self.model.predict(img_array, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = np.max(predictions[0])

            return self.class_names[predicted_class], confidence

        except Exception as e:
            print(f"Ошибка при обработке изображения {image_path}: {e}")
            return None, None

    def predict_test_folder(self):
        results = []

        print(f"\nКлассификация {len(self.test_files)} изображений:")
        print("-" * 50)

        for filename in self.test_files:
            image_path = os.path.join(self.test_dir, filename)
            predicted_class, confidence = self.predict_single_image(image_path)

            if predicted_class is not None:
                results.append({
                    'filename': filename,
                    'predicted_class': predicted_class,
                    'confidence': confidence
                })
                print(f"{filename:20} -> {predicted_class:15} (уверенность: {confidence:.2%})")
            else:
                print(f"{filename:20} -> Ошибка классификации")

        return results

    def plot_results(self, results):
        if not results:
            print("Нет результатов для визуализации")
            return

        num_images = min(6, len(results))
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        for i in range(num_images):
            result = results[i]
            image_path = os.path.join(self.test_dir, result['filename'])

            try:
                img = Image.open(image_path)
                axes[i].imshow(img)
                axes[i].set_title(
                    f"{result['predicted_class']}\n"
                    f"Уверенность: {result['confidence']:.2%}"
                )
                axes[i].axis('off')
            except:
                axes[i].text(0.5, 0.5, f"Ошибка загрузки\n{result['filename']}",
                             ha='center', va='center')
                axes[i].axis('off')

        for i in range(num_images, len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()
        plt.savefig('classification_results.png')
        plt.show()


def main():
    train_dir = 'C:/Users/ИСП-41/Desktop/imagesAI/images'
    test_dir = 'C:/Users/ИСП-41/Desktop/imagesAI/test'
    epochs = 10
    train_new_model = True

    classifier = ImageClassifier(train_dir, test_dir)

    if train_new_model:
        print("Подготовка данных...")
        classifier.prepare_data()
        print("Построение модели...")
        classifier.build_model()
        print("Обучение модели...")
        history = classifier.train(epochs=epochs)
    else:
        print("Загрузка данных...")
        classifier.prepare_data()
        print("Использование существующей модели...")

    print("Классификация изображений...")
    results = classifier.predict_test_folder()

    if results:
        classifier.plot_results(results)

        with open('classification_results.txt', 'w', encoding='utf-8') as f:
            f.write("Результаты классификации:\n")
            f.write("=" * 50 + "\n")
            for result in results:
                f.write(f"{result['filename']}: {result['predicted_class']} "
                        f"({result['confidence']:.2%})\n")
        print("\nРезультаты сохранены в 'classification_results.txt' и 'classification_results.png'")
    else:
        print("\nНе удалось получить результаты классификации")


if __name__ == "__main__":
    main()