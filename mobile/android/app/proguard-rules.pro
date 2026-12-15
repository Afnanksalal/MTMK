# Keep Kotlinx Serialization models for manifest, contracts, labels, and replay fixtures
-keepattributes *Annotation*, InnerClasses
-dontnote kotlinx.serialization.AnnotationsKt

-keepclassmembers class kotlinx.serialization.json.** {
    *** Companion;
}
-keepclasseswithmembers class kotlinx.serialization.json.** {
    kotlinx.serialization.KSerializer serializer(...);
}

-keep,includedescriptorclasses class com.mtmk.deploy.core.**$$serializer { *; }
-keepclassmembers class com.mtmk.deploy.core.** {
    *** Companion;
}
-keep,includedescriptorclasses class com.mtmk.deploy.replay.**$$serializer { *; }
-keepclassmembers class com.mtmk.deploy.replay.** {
    *** Companion;
}

# Keep LiteRT / TensorFlow Lite JNI entry points
-keep class org.tensorflow.lite.** { *; }
