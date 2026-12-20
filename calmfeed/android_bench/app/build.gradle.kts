plugins {
    id("com.android.application")
}

android {
    namespace = "com.example.calmfeedbench"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.example.calmfeedbench"
        minSdk = 26
        targetSdk = 36
        versionCode = 2
        versionName = "1.0.0"
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            // 个人侧载发布：沿用 debug 签名，可与先前的 debug 安装包直接覆盖安装
            signingConfig = signingConfigs.getByName("debug")
            isMinifyEnabled = false
            isShrinkResources = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.21.0")
}
