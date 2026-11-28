package org.futo.voiceinput.shared.whisper

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import org.futo.voiceinput.shared.ggml.BailLanguageException
import org.futo.voiceinput.shared.ggml.DecodingMode
import org.futo.voiceinput.shared.ggml.InferenceCancelledException
import org.futo.voiceinput.shared.types.InferenceState
import org.futo.voiceinput.shared.types.Language
import org.futo.voiceinput.shared.types.ModelInferenceCallback
import org.futo.voiceinput.shared.types.ModelLoader
import org.futo.voiceinput.shared.types.getLanguageFromWhisperString
import org.futo.voiceinput.shared.types.toWhisperString


data class MultiModelRunConfiguration(
    val primaryModel: ModelLoader,
    val languageSpecificModels: Map<Language, ModelLoader>
)

// Benchmarked on 97 LibriSpeech utterances + 125 TTS utterances: for English,
// beam 3 produced the same WER as beam 5 (3.77% vs 3.77% on LibriSpeech and
// 2.73% vs 2.73% on TTS) while using 16-22% less CPU time.  On 72 FLEURS
// multilingual utterances beam 3 was 0.37 pp worse, so the Balanced mode keeps
// beam 5 outside English.  Fast uses beam 3 everywhere.  Fastest additionally
// trims the audio context and switches to greedy decoding (the largest speed
// win and the largest accuracy cost).  Keep this policy in one place so the
// fallback model matches.
enum class DecodingSpeed {
    Balanced,
    Fast,
    Fastest
}

private fun decodingModeFor(languages: Set<Language>, speed: DecodingSpeed): DecodingMode =
    when (speed) {
        DecodingSpeed.Fastest -> DecodingMode.Greedy
        DecodingSpeed.Fast -> DecodingMode.BeamSearch3
        DecodingSpeed.Balanced ->
            if (languages.isNotEmpty() && languages.all { it == Language.English }) {
                DecodingMode.BeamSearch3
            } else {
                DecodingMode.BeamSearch5
            }
    }

internal fun trimsAudioContextFor(speed: DecodingSpeed): Boolean =
    speed == DecodingSpeed.Fastest

data class DecodingConfiguration(
    val glossary: List<String>,
    val languages: Set<Language>,
    val suppressSymbols: Boolean,
    val speed: DecodingSpeed = DecodingSpeed.Balanced
)

class MultiModelRunner(
    private val modelManager: ModelManager
) {
    suspend fun preload(runConfiguration: MultiModelRunConfiguration) = coroutineScope {
        val jobs = mutableListOf<Job>()

        jobs.add(launch(Dispatchers.Default) {
            modelManager.obtainModel(runConfiguration.primaryModel)
        })

        if (runConfiguration.languageSpecificModels.count() < 2) {
            runConfiguration.languageSpecificModels.forEach {
                jobs.add(launch(Dispatchers.Default) {
                    modelManager.obtainModel(it.value)
                })
            }
        }

        jobs.forEach { it.join() }
    }

    @Throws(InferenceCancelledException::class)
    suspend fun run(
        samples: FloatArray,
        runConfiguration: MultiModelRunConfiguration,
        decodingConfiguration: DecodingConfiguration,
        callback: ModelInferenceCallback
    ): String = coroutineScope {
        callback.updateStatus(InferenceState.LoadingModel)
        val primaryModel = modelManager.obtainModel(runConfiguration.primaryModel)

        val allowedLanguages = decodingConfiguration.languages.map { it.toWhisperString() }.toTypedArray()
        val bailLanguages = runConfiguration.languageSpecificModels.filter { it.value != runConfiguration.primaryModel }.keys.map { it.toWhisperString() }.toTypedArray()

        val glossary = if(decodingConfiguration.glossary.isNotEmpty()) {
            "(Glossary: " + decodingConfiguration.glossary.joinToString(separator = ", ") + ")"
        } else {
            ""
        }

        val result = try {
            callback.updateStatus(InferenceState.Encoding)
            primaryModel.infer(
                samples = samples,
                prompt = glossary,
                languages = allowedLanguages,
                bailLanguages = bailLanguages,
                decodingMode = decodingModeFor(decodingConfiguration.languages, decodingConfiguration.speed),
                trimsAudioContext = trimsAudioContextFor(decodingConfiguration.speed),
                suppressNonSpeechTokens = decodingConfiguration.suppressSymbols,
                partialResultCallback = {
                    callback.partialResult(it)
                }
            )
        } catch(e: BailLanguageException) {
            callback.updateStatus(InferenceState.SwitchingModel)
            val language = getLanguageFromWhisperString(e.language)

            val specificModelLoader = runConfiguration.languageSpecificModels[language]!!
            val specificModel = modelManager.obtainModel(specificModelLoader)

            specificModel.infer(
                samples = samples,
                prompt = glossary,
                languages = arrayOf(e.language),
                bailLanguages = arrayOf(),
                decodingMode = decodingModeFor(listOfNotNull(language).toSet(), decodingConfiguration.speed),
                trimsAudioContext = trimsAudioContextFor(decodingConfiguration.speed),
                suppressNonSpeechTokens = decodingConfiguration.suppressSymbols,
                partialResultCallback = {
                    callback.partialResult(it)
                }
            )
        }

        return@coroutineScope result
    }

    fun cancelAll() {
        modelManager.cancelAll()
    }
}