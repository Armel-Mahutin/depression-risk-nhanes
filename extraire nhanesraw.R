# Extrait de NHANESraw (package R NHANES, ProjectMOSAIC) les colonnes utiles au projet.
# NHANESraw contient les vrais participants des cycles 2009-2010 et 2011-2012,
# sans rééchantillonnage, avec les poids et le plan de sondage.
# Source : https://github.com/ProjectMOSAIC/NHANES (data/NHANESraw.rda)
# install.packages("NHANES")
library(NHANES)
cols <- c("ID", "SurveyYr", "Age", "Gender", "Race1", "Education", "MaritalStatus",
          "Poverty", "HomeOwn", "Work", "BMI", "PhysActive", "SleepHrsNight",
          "SleepTrouble", "AlcoholYear", "Smoke100", "SmokeNow", "HealthGen",
          "DaysPhysHlthBad", "Diabetes", "LittleInterest", "Depressed",
          "WTINT2YR", "WTMEC2YR", "SDMVPSU", "SDMVSTRA")
d <- NHANESraw[NHANESraw$Age >= 18, cols]
write.csv(d, "nhanesraw.csv", row.names = FALSE)
cat(nrow(d), "adultes exportés\n")
