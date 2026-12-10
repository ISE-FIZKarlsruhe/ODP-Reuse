package org.odpreuse.owlapimetrics;

import java.io.BufferedWriter;
import java.io.File;
import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.function.Function;

/**
 * Batch driver: measure every file of a list, one TSV row per file.
 *
 * <pre>
 * java -Xmx3g -jar owlapi-metrics-1.1.0-all.jar --list files.txt --out metrics.tsv
 *      [--base DIR] [--timeout-s 300] [--max-mb 0] [--no-annotations]
 * </pre>
 *
 * With --base, relative paths of the list are resolved against DIR (the corpus
 * root) and recorded in the path column as given; error messages name files
 * the same way, so the TSV holds no local paths. --no-annotations loads the
 * files without their annotation axioms (OWLOntologyLoaderConfiguration
 * .setLoadAnnotationAxioms(false)): the fallback for a giant file that failed
 * with them; every row says which way it was loaded (annotations_loaded).
 *
 * Rows are appended and flushed one by one (the header only when the output is
 * new), so a run can be resumed with the files that have no row yet. Every row,
 * failures included, records the -Xmx and the per-file timeout it ran under
 * (columns xmx, timeout_s) and the file size. Guards:
 * <ul>
 * <li>size: files above --max-mb (when &gt; 0) get status skipped_size and are
 * never loaded; no other status means "not attempted";</li>
 * <li>time: a file without a result after --timeout-s gets status timeout and
 * the JVM exits with {@link #EXIT_TIMEOUT}, which also stops the stuck parser
 * thread;</li>
 * <li>memory: the heap is capped by -Xmx; an OutOfMemoryError gets status oom
 * and the JVM exits with {@link #EXIT_OOM}, so the next file starts in a clean
 * heap.</li>
 * </ul>
 * The Python driver (pipeline/odpstats/owlapi.py) restarts the tool with the
 * remaining files after either exit, and records "crashed" for a file during
 * which the JVM died without writing a row.
 */
public final class Main {

    public static final int EXIT_OK = 0;
    public static final int EXIT_USAGE = 1;
    public static final int EXIT_TIMEOUT = 3;
    public static final int EXIT_OOM = 4;

    private Main() {}

    /** The command line. */
    static final class Options {
        String list;
        String out;
        String base;
        long timeoutS = 300;
        double maxMb = 0;
        boolean loadAnnotations = true;
    }

    /** Parse the command line; IllegalArgumentException on a usage error. */
    static Options parse(String[] args) {
        Options o = new Options();
        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            if (a.equals("--no-annotations")) {
                o.loadAnnotations = false;
                continue;
            }
            if (i + 1 >= args.length) {
                throw new IllegalArgumentException("missing value after " + a);
            }
            String v = args[++i];
            switch (a) {
                case "--list": o.list = v; break;
                case "--out": o.out = v; break;
                case "--base": o.base = v; break;
                case "--timeout-s": o.timeoutS = Long.parseLong(v); break;
                case "--max-mb": o.maxMb = Double.parseDouble(v); break;
                default: throw new IllegalArgumentException("unknown option " + a);
            }
        }
        if (o.list == null || o.out == null) {
            throw new IllegalArgumentException("--list and --out are required");
        }
        return o;
    }

    public static void main(String[] args) throws IOException {
        // Never read external DTDs, schemas or entities, whichever XML parser runs.
        System.setProperty("javax.xml.accessExternalDTD", "");
        System.setProperty("javax.xml.accessExternalSchema", "");
        System.setProperty("javax.xml.accessExternalStylesheet", "");

        Options o;
        try {
            o = parse(args);
        } catch (IllegalArgumentException e) {
            System.err.println("owlapi-metrics: " + e.getMessage());
            System.err.println("usage: --list FILE --out TSV [--base DIR] [--timeout-s N] "
                + "[--max-mb X] [--no-annotations]");
            System.exit(EXIT_USAGE);
            return;
        }
        List<String> paths = new ArrayList<>();
        for (String line : Files.readAllLines(Paths.get(o.list), StandardCharsets.UTF_8)) {
            if (!line.trim().isEmpty()) {
                paths.add(line.trim());
            }
        }
        Map<String, String> runInfo = new LinkedHashMap<>();
        runInfo.put("xmx", jvmXmx());
        runInfo.put("timeout_s", Long.toString(o.timeoutS));
        runInfo.put("annotations_loaded", Boolean.toString(o.loadAnnotations));
        boolean annotations = o.loadAnnotations;
        System.exit(run(paths, Paths.get(o.out), o.timeoutS, o.maxMb,
            o.base == null ? null : Paths.get(o.base), runInfo,
            f -> Metrics.ofFile(f, annotations)));
    }

    /** The -Xmx this JVM was started with, as given; else its maximum heap. */
    static String jvmXmx() {
        String xmx = "";
        for (String a : ManagementFactory.getRuntimeMXBean().getInputArguments()) {
            if (a.startsWith("-Xmx")) {
                xmx = a.substring(4);
            }
        }
        return xmx.isEmpty() ? (Runtime.getRuntime().maxMemory() >> 20) + "m" : xmx;
    }

    static int run(List<String> paths, Path out, long timeoutS, double maxMb,
                   Function<File, Map<String, String>> compute) throws IOException {
        return run(paths, out, timeoutS, maxMb, null, Collections.emptyMap(), compute);
    }

    static int run(List<String> paths, Path out, long timeoutS, double maxMb, Path base,
                   Function<File, Map<String, String>> compute) throws IOException {
        return run(paths, out, timeoutS, maxMb, base, Collections.emptyMap(), compute);
    }

    /**
     * Measure {@code paths} into {@code out}. A relative path is resolved
     * against {@code base} when given. {@code runInfo} (xmx, timeout_s,
     * annotations_loaded) fills those columns of every row that leaves them
     * empty, failures included.
     */
    static int run(List<String> paths, Path out, long timeoutS, double maxMb, Path base,
                   Map<String, String> runInfo,
                   Function<File, Map<String, String>> compute) throws IOException {
        boolean header = !Files.exists(out) || Files.size(out) == 0;
        ExecutorService ex = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "owlapi-metrics-worker");
            t.setDaemon(true);
            return t;
        });
        try (BufferedWriter w = Files.newBufferedWriter(out, StandardCharsets.UTF_8,
            StandardOpenOption.CREATE, StandardOpenOption.APPEND)) {
            if (header) {
                w.write(String.join("\t", Metrics.COLUMNS));
                w.write("\n");
                w.flush();
            }
            for (String p : paths) {
                File f = base == null ? new File(p) : base.resolve(p).toFile();
                Row row = new Row(w, p, f, base, runInfo);
                if (maxMb > 0 && f.length() > maxMb * 1024 * 1024) {
                    row.write(Metrics.failure(f, "skipped_size",
                        "not attempted: " + f.length() + " bytes > --max-mb " + maxMb + " MB"));
                    continue;
                }
                Future<Map<String, String>> fut = ex.submit(() -> compute.apply(f));
                try {
                    row.write(fut.get(timeoutS, TimeUnit.SECONDS));
                } catch (TimeoutException e) {
                    fut.cancel(true);
                    row.write(Metrics.failure(f, "timeout", "no result after " + timeoutS + " s"));
                    return EXIT_TIMEOUT;
                } catch (ExecutionException e) {
                    Throwable c = e.getCause();
                    if (c instanceof OutOfMemoryError) {
                        row.write(Metrics.failure(f, "oom", "OutOfMemoryError: " + c.getMessage()));
                        return EXIT_OOM;
                    }
                    row.write(Metrics.failure(f, "error", c.getClass().getSimpleName() + ": "
                        + c.getMessage()));
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    return EXIT_USAGE;
                }
            }
        } finally {
            ex.shutdownNow();
        }
        return EXIT_OK;
    }

    /** One output row: the path as given, run settings, and path-free messages. */
    private static final class Row {
        final BufferedWriter w;
        final String path;
        final File file;
        final Path base;
        final Map<String, String> runInfo;

        Row(BufferedWriter w, String path, File file, Path base, Map<String, String> runInfo) {
            this.w = w;
            this.path = path;
            this.file = file;
            this.base = base;
            this.runInfo = runInfo;
        }

        void write(Map<String, String> row) throws IOException {
            List<String> cells = new ArrayList<>(Metrics.COLUMNS.size());
            for (String c : Metrics.COLUMNS) {
                String v = c.equals("path") ? path : row.get(c);
                if ((v == null || v.isEmpty()) && runInfo.containsKey(c)) {
                    v = runInfo.get(c);
                }
                if (c.equals("error") && v != null) {
                    v = relativise(v, file, path, base);
                }
                cells.add(v == null ? "" : v.replace('\t', ' ').replace('\r', ' ').replace('\n', ' '));
            }
            w.write(String.join("\t", cells));
            w.write("\n");
            w.flush();
        }
    }

    /**
     * {@code text} with the measured file's absolute location replaced by the
     * path as given, and {@code base}'s location (any other file under it) by
     * nothing, in every spelling a message may use: the platform path, the
     * same with forward slashes, and the file: URIs.
     */
    static String relativise(String text, File file, String given, Path base) {
        if (text == null || text.isEmpty()) {
            return text;
        }
        String out = text;
        for (String s : spellings(file.getAbsoluteFile().toPath())) {
            out = out.replace(s, given);
        }
        if (base != null) {
            for (String s : spellings(base.toAbsolutePath())) {
                out = out.replace(s + "/", "").replace(s + "\\", "");
            }
        }
        return out;
    }

    private static Set<String> spellings(Path p) {
        Set<String> out = new LinkedHashSet<>();
        String plain = p.toString();
        String uri = p.toUri().toString();                 // file:///C:/...
        String fileUri = p.toFile().toURI().toString();    // file:/C:/...
        for (String s : new String[] {uri, fileUri, plain, plain.replace('\\', '/')}) {
            while (s.endsWith("/") || s.endsWith("\\")) {
                s = s.substring(0, s.length() - 1);
            }
            if (!s.isEmpty()) {
                out.add(s);
            }
        }
        List<String> sorted = new ArrayList<>(out);
        sorted.sort((a, b) -> b.length() - a.length());     // longest first
        return new LinkedHashSet<>(sorted);
    }
}
