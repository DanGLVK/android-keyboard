package org.futo.whispertest;

import android.app.Activity;
import android.graphics.Color;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;

public class MainActivity extends Activity {
    static {
        System.loadLibrary("whisper_test");
    }

    private static native String nativeRun(
            String modelPath,
            String wavPath,
            int mode,
            String driverDir,
            String driverName,
            String hookDir,
            String redirectDir,
            String logPath,
            int threads,
            int beam);

    private TextView status;
    private File resultFile;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = (int) (16 * getResources().getDisplayMetrics().density);
        root.setPadding(pad, pad, pad, pad);

        TextView paths = new TextView(this);
        paths.setText("Model: " + modelFile().getAbsolutePath()
                + "\nWAV: " + wavFile().getAbsolutePath()
                + "\n\nPush files with adb, then tap a backend.");
        paths.setTextSize(13);
        root.addView(paths);

        root.addView(button("CPU", 0));
        root.addView(button("Vulkan (vendor Adreno)", 1));
        root.addView(button("Vulkan (Turnip / AdrenoTools)", 2));

        Button clear = new Button(this);
        clear.setText("Clear");
        clear.setOnClickListener(v -> status.setText(""));
        root.addView(clear);

        ScrollView scroll = new ScrollView(this);
        status = new TextView(this);
        status.setTextSize(12);
        status.setTextIsSelectable(true);
        status.setPadding(0, pad, 0, 0);
        scroll.addView(status);
        root.addView(scroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        setContentView(root);

        resultFile = new File(getExternalFilesDir(null), "results.txt");
        copyDriver();

        if (getIntent().getBooleanExtra("autorun", false)) {
            int mode = getIntent().getIntExtra("mode", -1);
            if (mode >= 0) {
                run(mode, "autorun mode=" + mode);
            }
        }
    }

    private Button button(String label, int mode) {
        Button b = new Button(this);
        b.setText(label);
        b.setOnClickListener(v -> run(mode, label));
        return b;
    }

    private File modelFile() {
        return new File(getExternalFilesDir(null), "model.bin");
    }

    private File wavFile() {
        return new File(getExternalFilesDir(null), "test.wav");
    }

    private void copyDriver() {
        File dstDir = new File(getFilesDir(), "drivers/turnip");
        if (!dstDir.exists() && !dstDir.mkdirs()) {
            append("cannot create " + dstDir);
            return;
        }
        for (String name : new String[]{"vulkan.ad07XX.so", "meta.json"}) {
            File dst = new File(dstDir, name);
            try (InputStream in = getAssets().open("turnip/" + name);
                 OutputStream out = new FileOutputStream(dst)) {
                byte[] buf = new byte[1 << 16];
                int n;
                while ((n = in.read(buf)) > 0) {
                    out.write(buf, 0, n);
                }
            } catch (IOException e) {
                append("copy " + name + " failed: " + e);
            }
        }
        append("Turnip driver ready: " + dstDir);
    }

    private void run(int mode, String label) {
        File model = modelFile();
        File wav = wavFile();
        if (!model.isFile() || !wav.isFile()) {
            append("missing model.bin or test.wav in " + getExternalFilesDir(null));
            return;
        }

        int threads = Runtime.getRuntime().availableProcessors();
        String driverDir = new File(getFilesDir(), "drivers/turnip").getAbsolutePath() + "/";
        String hookDir = getApplicationInfo().nativeLibraryDir + "/";
        String redirectDir = new File(getFilesDir(), "vk_file_redirect").getAbsolutePath() + "/";
        new File(redirectDir).mkdirs();

        append("\n=== " + label + " (" + threads + " threads) ===");
        new Thread(() -> {
            long t0 = System.currentTimeMillis();
            String result;
            try {
                result = nativeRun(model.getAbsolutePath(), wav.getAbsolutePath(), mode,
                        driverDir, "vulkan.ad07XX.so", hookDir, redirectDir,
                        new File(getExternalFilesDir(null), "whisper.log").getAbsolutePath(),
                        threads, 3);
            } catch (Throwable t) {
                result = "native failure: " + t;
            }
            long dt = System.currentTimeMillis() - t0;
            String line = result + "\nwall=" + dt + " ms";
            append(line);
            save(line);
        }).start();
    }

    private void append(String text) {
        runOnUiThread(() -> {
            status.append(text + "\n");
        });
    }

    private void save(String text) {
        try {
            String stamp = new SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(new Date());
            try (FileOutputStream out = new FileOutputStream(resultFile, true)) {
                out.write((stamp + "\n" + text + "\n\n").getBytes());
            }
        } catch (IOException ignored) {
        }
    }
}
