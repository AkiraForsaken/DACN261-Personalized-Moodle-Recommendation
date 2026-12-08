<?php
// Delete every simulated learner (ID number SIM-...) with their quiz attempts,
// log rows and completion records. Real users and the course itself are not touched.
//
// Usage: php remove_simulated.php

require(__DIR__ . '/lib.php');

$users = setup_simulated_users();
$attemptsremoved = 0;
$quizzes = [];
foreach ($users as $user) {
    foreach ($DB->get_records('quiz_attempts', ['userid' => $user->id]) as $attempt) {
        $quizzes[$attempt->quiz] ??= $DB->get_record('quiz', ['id' => $attempt->quiz], '*', MUST_EXIST);
        quiz_delete_attempt($attempt, $quizzes[$attempt->quiz]);
        $attemptsremoved++;
    }
    foreach (['course_modules_completion', 'course_modules_viewed', 'course_completions',
            'course_completion_crit_compl'] as $table) {
        $DB->delete_records($table, ['userid' => $user->id]);
    }
    delete_user($user);
}
// delete_user() and the attempt deletions log events too: flush the buffered log
// writer, then remove every row by or about the removed learners.
get_log_manager(true);
foreach (array_chunk(array_map(fn($user) => (int) $user->id, array_values($users)), 500) as $ids) {
    [$byuser, $byparams] = $DB->get_in_or_equal($ids, SQL_PARAMS_NAMED, 'u');
    [$aboutuser, $aboutparams] = $DB->get_in_or_equal($ids, SQL_PARAMS_NAMED, 'r');
    $DB->delete_records_select('logstore_standard_log', "userid {$byuser} OR relateduserid {$aboutuser}",
        $byparams + $aboutparams);
}
\cache::make('core', 'completion')->purge();
cli_writeln('Removed ' . count($users) . " simulated learners and {$attemptsremoved} attempts.");
setup_result(['users_removed' => count($users), 'attempts_removed' => $attemptsremoved]);
