package org.odpreuse.owlapimetrics;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The batch loop: one TSV row per input file, written as soon as it is known,
 * and a distinct exit status when the JVM should be replaced (timeout, out of
 * memory) so the Python driver can restart after the offending file.
 */
class MainTest {

    @TempDir
    Path dir;

    List<String> files(String... names) throws IOException {
        List<String> out = new ArrayList<>();
        for (String n : names) {
            Path p = dir.resolve(n);
            Files.write(p, "x".getBytes(StandardCharsets.UTF_8));
            out.add(p.toString());
        }
        return out;
    }

    static Map<String, String> row(File f, String status, String error) {
        Map<String, String> r = new LinkedHashMap<>();
        for (String c : Metrics.COLUMNS) {
            r.put(c, "");
        }
        r.put("path", f.getPath());
        r.put("status", status);
        r.put("error", error);
        return r;
    }

    List<String[]> read(Path tsv) throws IOException {
        List<String[]> out = new ArrayList<>();
        for (String line : Files.readAllLines(tsv, StandardCharsets.UTF_8)) {
            out.add(line.split("\t", -1));
        }
        return out;
    }

    @Test
    void oneRowPerFileAfterOneHeader() throws IOException {
        Path out = dir.resolve("m.tsv");
        List<String> in = files("a.owl", "b.owl");

        int rc = Main.run(in, out, 30, 0, f -> row(f, "ok", ""));

        assertEquals(0, rc);
        List<String[]> rows = read(out);
        assertEquals(3, rows.size());
        assertEquals(Metrics.COLUMNS, List.of(rows.get(0)));
        assertEquals("ok", rows.get(2)[1]);
    }

    @Test
    void relativePathsAreResolvedAgainstTheBaseAndRecordedAsGiven() throws IOException {
        Path base = dir.resolve("corpus");
        Files.createDirectories(base.resolve("github"));
        Files.write(base.resolve("github").resolve("a.owl"), "x".getBytes(StandardCharsets.UTF_8));
        Path out = dir.resolve("m.tsv");

        int rc = Main.run(List.of("github/a.owl"), out, 30, 0, base,
            f -> row(f, f.isFile() ? "ok" : "not_found", ""));

        assertEquals(0, rc);
        String[] r = read(out).get(1);
        assertEquals("github/a.owl", r[0]);
        assertEquals("ok", r[1]);
    }

    @Test
    void appendingKeepsASingleHeader() throws IOException {
        Path out = dir.resolve("m.tsv");
        Main.run(files("a.owl"), out, 30, 0, f -> row(f, "ok", ""));

        Main.run(files("b.owl"), out, 30, 0, f -> row(f, "ok", ""));

        List<String[]> rows = read(out);
        assertEquals(3, rows.size());
        assertTrue(rows.get(2)[0].endsWith("b.owl"));
    }

    @Test
    void aFileThatRunsTooLongGetsATimeoutRowAndStopsTheBatch() throws IOException {
        Path out = dir.resolve("m.tsv");
        Function<File, Map<String, String>> slow = f -> {
            if (f.getName().equals("slow.owl")) {
                try {
                    Thread.sleep(60_000);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }
            return row(f, "ok", "");
        };

        int rc = Main.run(files("a.owl", "slow.owl", "c.owl"), out, 1, 0, slow);

        assertEquals(Main.EXIT_TIMEOUT, rc);
        List<String[]> rows = read(out);
        assertEquals(3, rows.size());   // header, a, slow; c is left for the restart
        assertEquals("timeout", rows.get(2)[1]);
    }

    @Test
    void outOfMemoryGetsARowAndItsOwnExitStatus() throws IOException {
        Path out = dir.resolve("m.tsv");

        int rc = Main.run(files("big.owl", "c.owl"), out, 30, 0, f -> {
            throw new OutOfMemoryError("Java heap space");
        });

        assertEquals(Main.EXIT_OOM, rc);
        List<String[]> rows = read(out);
        assertEquals(2, rows.size());
        assertEquals("oom", rows.get(1)[1]);
    }

    @Test
    void filesAboveTheSizeLimitAreSkippedAndReported() throws IOException {
        Path out = dir.resolve("m.tsv");

        int rc = Main.run(files("a.owl"), out, 30, 1e-9, f -> {
            throw new AssertionError("must not be loaded");
        });

        assertEquals(0, rc);
        assertEquals("skipped_size", read(out).get(1)[1]);
    }

    static final Map<String, String> RUN = Map.of("xmx", "1g", "timeout_s", "30",
        "annotations_loaded", "true");

    String cell(String[] row, String column) {
        return row[Metrics.COLUMNS.indexOf(column)];
    }

    @Test
    void everyRowRecordsTheHeapAndTimeoutItRanUnderAndTheFileSize() throws IOException {
        Path out = dir.resolve("m.tsv");

        int rc = Main.run(files("big.owl", "c.owl"), out, 30, 0, null, RUN, f -> {
            throw new OutOfMemoryError("Java heap space");
        });

        assertEquals(Main.EXIT_OOM, rc);
        String[] r = read(out).get(1);
        assertEquals("oom", cell(r, "status"));
        assertEquals("1g", cell(r, "xmx"));
        assertEquals("30", cell(r, "timeout_s"));
        assertEquals("1", cell(r, "size_bytes"));
        assertEquals("true", cell(r, "annotations_loaded"));
    }

    @Test
    void aFileAboveTheDeclaredSizeLimitIsNeverAttemptedAndSaysUnderWhichLimit()
        throws IOException {
        Path out = dir.resolve("m.tsv");

        Main.run(files("a.owl"), out, 30, 1e-9, null, RUN, f -> {
            throw new AssertionError("must not be loaded");
        });

        String[] r = read(out).get(1);
        assertEquals("skipped_size", cell(r, "status"));
        assertEquals("1g", cell(r, "xmx"));
        assertTrue(cell(r, "error").contains("MB"), cell(r, "error"));
    }

    @Test
    void errorMessagesNameFilesRelativeToTheBase() throws IOException {
        Path base = dir.resolve("corpus");
        Files.createDirectories(base.resolve("github"));
        Files.write(base.resolve("github").resolve("a.owl"), "x".getBytes(StandardCharsets.UTF_8));
        Path out = dir.resolve("m.tsv");

        Main.run(List.of("github/a.owl"), out, 30, 0, base, RUN,
            f -> row(f, "error", "Problem parsing " + f.toURI() + " and " + f.getAbsolutePath()));

        String error = cell(read(out).get(1), "error");
        assertEquals("Problem parsing github/a.owl and github/a.owl", error);
    }

    @Test
    void theOptionsAreParsedWithoutRunning() {
        Main.Options o = Main.parse(new String[] {"--list", "l.txt", "--out", "o.tsv",
            "--timeout-s", "3600", "--no-annotations"});
        assertEquals(3600, o.timeoutS);
        assertFalse(o.loadAnnotations);
        assertTrue(Main.parse(new String[] {"--list", "l", "--out", "o"}).loadAnnotations);
    }

    @Test
    void tabsAndNewlinesInMessagesCannotBreakTheTable() throws IOException {
        Path out = dir.resolve("m.tsv");

        Main.run(files("a.owl"), out, 30, 0, f -> row(f, "error", "line1\nline2\tcol"));

        List<String[]> rows = read(out);
        assertEquals(2, rows.size());
        assertEquals(Metrics.COLUMNS.size(), rows.get(1).length);
    }
}
