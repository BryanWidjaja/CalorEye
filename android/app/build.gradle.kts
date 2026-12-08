plugins {
    alias(libs.plugins.android.application)
}

val bundleName = providers.gradleProperty("caloreyeBundleDir").getOrElse("baseline-v3-wide")

val syncBundleAssets by tasks.registering(Copy::class) {
    from(rootProject.layout.projectDirectory.dir("../data/models/$bundleName")) {
        include("stage_one.pte", "stage_two.pte", "label_space.json", "policy.json")
    }
    from(rootProject.layout.projectDirectory.file("../backend/data/nutrition_v1.csv")) {
        rename { "nutrition.csv" }
    }
    into(layout.projectDirectory.dir("src/main/assets/bundle"))
}

tasks.named("preBuild").configure {
    dependsOn(syncBundleAssets)
}

android {
    namespace = "com.example.caloreye"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        applicationId = "com.example.caloreye"
        minSdk = 37
        targetSdk = 37
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    flavorDimensions += "environment"

    productFlavors {
        create("prod") {
            dimension = "environment"
        }

        create("dev") {
            dimension = "environment"
            minSdk = 34
            applicationIdSuffix = ".dev"
        }
    }

    androidResources {
        noCompress += "pte"
    }

    buildTypes {
        release {
            optimization {
                enable = false
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
}

dependencies {
    implementation(libs.androidx.activity.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.androidx.constraintlayout)
    implementation(libs.androidx.core.ktx)
    implementation(libs.material)
    implementation(libs.executorch.android)
    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.junit)
}
